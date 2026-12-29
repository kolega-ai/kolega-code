"""A keep-alive stub endpoint for tests that must observe a real pooled connection.

It answers the OpenAI Chat Completions, OpenAI Responses and Anthropic Messages
wire shapes with a single ``pong`` and counts its open connections, so a test can
see a vendor client's socket being released rather than a mock's close being
called (kolega-ai/kolega-code#1349).
"""

from __future__ import annotations

import asyncio
import gc
import json
import socket
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, cast

import pytest

RESPONSES_SSE_DONE_EVENT = "response.completed"


class StubLLMServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), StubLLMHandler)
        self.open_connections = 0
        self.requests: list[str] = []

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}/v1"


def _responses_sse() -> str:
    item: dict[str, Any] = {
        "type": "message",
        "id": "msg_1",
        "status": "completed",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "pong", "annotations": []}],
    }
    part = {"type": "output_text", "text": "pong", "annotations": []}
    response = {
        "id": "resp_1",
        "object": "response",
        "created_at": 1700000000,
        "status": "completed",
        "model": "stub-model",
        "output": [item],
        "usage": {"input_tokens": 5, "output_tokens": 1, "total_tokens": 6},
    }
    events: list[dict[str, Any]] = [
        {"type": "response.created", "response": {**response, "status": "in_progress", "output": []}},
        {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {**item, "status": "in_progress", "content": []},
        },
        {
            "type": "response.content_part.added",
            "item_id": "msg_1",
            "output_index": 0,
            "content_index": 0,
            "part": {**part, "text": ""},
        },
        {
            "type": "response.output_text.delta",
            "item_id": "msg_1",
            "output_index": 0,
            "content_index": 0,
            "delta": "pong",
        },
        {
            "type": "response.output_text.done",
            "item_id": "msg_1",
            "output_index": 0,
            "content_index": 0,
            "text": "pong",
        },
        {"type": "response.content_part.done", "item_id": "msg_1", "output_index": 0, "content_index": 0, "part": part},
        {"type": "response.output_item.done", "output_index": 0, "item": item},
        {"type": RESPONSES_SSE_DONE_EVENT, "response": response},
    ]
    return "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)


class StubLLMHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    @property
    def stub(self) -> StubLLMServer:
        return cast(StubLLMServer, self.server)

    def setup(self) -> None:
        super().setup()
        self.stub.open_connections += 1

    def finish(self) -> None:
        try:
            super().finish()
        finally:
            self.stub.open_connections -= 1

    def _respond(self, payload: Any, content_type: str = "application/json") -> None:
        body = payload.encode() if isinstance(payload, str) else json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        path = self.path.split("?", 1)[0]
        self.stub.requests.append(path)
        if path.endswith("/chat/completions"):
            self._respond(
                {
                    "id": "chatcmpl-1",
                    "object": "chat.completion",
                    "created": 1700000000,
                    "model": "stub-model",
                    "choices": [
                        {"index": 0, "message": {"role": "assistant", "content": "pong"}, "finish_reason": "stop"}
                    ],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
                }
            )
        elif path.endswith("/responses"):
            self._respond(_responses_sse(), content_type="text/event-stream")
        elif path.endswith("/messages/count_tokens"):
            self._respond({"input_tokens": 12})
        elif path.endswith("/messages"):
            self._respond(
                {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "model": "stub-model",
                    "content": [{"type": "text", "text": "pong"}],
                    "stop_reason": "end_turn",
                    "stop_sequence": None,
                    "usage": {"input_tokens": 5, "output_tokens": 1},
                }
            )
        else:
            self._respond({"ok": True})

    def do_GET(self) -> None:
        self.stub.requests.append(self.path)
        self._respond({"data": []})

    def log_message(self, format: str, *args: Any) -> None:
        pass


def refuse_non_loopback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the stub the only endpoint a test can reach."""
    connect = socket.socket.connect

    def guarded(sock: socket.socket, address: Any) -> None:
        host = address[0] if isinstance(address, tuple) else address
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise OSError(f"refused non-loopback connect to {address!r}")
        connect(sock, address)

    monkeypatch.setattr(socket.socket, "connect", guarded)


async def await_open_connections(server: StubLLMServer, expected: int) -> None:
    """The server thread notices an accepted or released socket on its own schedule."""
    deadline = time.monotonic() + 10
    while server.open_connections != expected and time.monotonic() < deadline:
        await asyncio.sleep(0.01)
    assert server.open_connections == expected


async def collect_until_fixed_point(iterations: int = 5) -> None:
    """Full-collect until a pass frees nothing, capped at ``iterations``.

    A pass that returns zero proves the preceding pass already collected every
    unreachable cycle; repeating it only rescans the worker's live heap.
    """
    for _ in range(iterations):
        await asyncio.sleep(0)
        if gc.collect() == 0:
            break


def collect_stranded_clients() -> None:
    """Collect vendor clients that earlier tests leaked, on a loop that swallows their reports.

    A client that was never closed raises "Event loop is closed" from whichever
    loop collects it, so a two-loop test must first clear garbage it did not
    create or be blamed for it.
    """

    async def collect() -> None:
        asyncio.get_running_loop().set_exception_handler(lambda _loop, _context: None)
        await collect_until_fixed_point(3)

    asyncio.run(collect())
