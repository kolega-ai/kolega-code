"""Fixtures for tests that observe a real pooled vendor connection."""

from __future__ import annotations

import threading
from typing import Iterator

import pytest

from ._stub_llm_server import StubLLMServer, refuse_non_loopback


@pytest.fixture
def loopback_only(monkeypatch: pytest.MonkeyPatch) -> None:
    refuse_non_loopback(monkeypatch)


@pytest.fixture
def stub_llm(loopback_only: None) -> Iterator[StubLLMServer]:
    server = StubLLMServer()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
