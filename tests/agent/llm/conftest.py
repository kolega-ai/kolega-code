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
    # HTTPServer.shutdown() blocks until serve_forever()'s poll returns; the 0.5 s
    # default adds half a second to every teardown.
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
