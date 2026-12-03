"""TUI feature tests operate on a ready app, not its first loading frame."""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import pytest
from textual import _wait as textual_wait
from textual.pilot import Pilot

from kolega_code.cli.app import KolegaCodeApp

from . import _textual_style_cache
from ._textual_css_cache import install as install_textual_css_cache

# Every TUI test builds an app with the same CSS sources; parse each once per worker.
install_textual_css_cache()

# Each test mounts a new app, but the same screens produce the same computed
# node rules; reuse them across apps instead of re-running selector matching.
if os.environ.get("KOLEGA_TEST_STYLE_CACHE", "1") != "0":
    _textual_style_cache.install()

_style_cache_module: str | None = None


def pytest_runtest_setup(item: pytest.Item) -> None:
    """Drop the rule cache between modules so a worker retains one module's apps."""
    global _style_cache_module
    module = str(item.path)
    if module != _style_cache_module:
        _style_cache_module = module
        _textual_style_cache.clear()


# Pilot.pause() waits for CPU idle in SLEEP_GRANULARITY sleeps. TUI tests pause
# thousands of times, so the stock 20 ms interval is a large share of a fast
# test's cost; 5 ms keeps the CPU-idle check with a quarter of that overhead.
textual_wait.SLEEP_GRANULARITY = 0.005


@pytest.fixture(autouse=True)
def ready_tui_run_test(monkeypatch: pytest.MonkeyPatch) -> None:
    """Retain the ready-app contract of existing feature tests.

    Production startup now runs *after* the first paint. Lifecycle tests call
    ``App.run_test(app, ...)`` directly to exercise that loading interval;
    ``app.run_test(...)`` waits for real initialization, never a guessed sleep.
    """
    run_test = KolegaCodeApp.run_test

    @asynccontextmanager
    async def ready(app: KolegaCodeApp, **kwargs: Any) -> AsyncIterator[Pilot]:
        async with run_test(app, **kwargs) as pilot:
            await asyncio.wait_for(app._startup_complete.wait(), timeout=10)
            await pilot.pause()
            yield pilot

    monkeypatch.setattr(KolegaCodeApp, "run_test", ready)
