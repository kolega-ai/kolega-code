"""AWS event-stream frame encoder and ConverseStream fixtures for Bedrock provider tests.

Payloads follow the real wire shape (captured live, 2026-12-03): each frame's payload is
the named member's value, not nested under the event name — only SDK bodies are.
"""

from __future__ import annotations

import json
import struct
import zlib
from typing import Any, Iterable, Optional


def encode_frame(
    event_type: Optional[str],
    payload: Any,
    *,
    message_type: str = "event",
    exception_type: Optional[str] = None,
    content_type: str = "application/json",
) -> bytes:
    def header(name: str, value: str) -> bytes:
        raw = value.encode("utf-8")
        return bytes([len(name)]) + name.encode("utf-8") + bytes([7]) + struct.pack(">H", len(raw)) + raw

    headers = header(":message-type", message_type) + header(":content-type", content_type)
    if event_type is not None:
        headers += header(":event-type", event_type)
    if exception_type is not None:
        headers += header(":exception-type", exception_type)
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    prelude = struct.pack(">II", 16 + len(headers) + len(body), len(headers))
    message = prelude + struct.pack(">I", zlib.crc32(prelude) & 0xFFFFFFFF) + headers + body
    return message + struct.pack(">I", zlib.crc32(message) & 0xFFFFFFFF)


def encode_events(events: Iterable[tuple[str, Any]]) -> bytes:
    return b"".join(encode_frame(event_type, payload) for event_type, payload in events)


def converse_stream_events(*, sdk_shape: bool = False) -> list[tuple[str, Any]]:
    """A text block followed by a tool-use block, with cache-inclusive usage at the end.

    ``sdk_shape=True`` nests each payload under its event name the way boto3 returns it.
    """
    events: list[tuple[str, Any]] = [
        ("messageStart", {"p": "abcdefghijklmnopq", "role": "assistant"}),
        ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "Hel"}, "p": "abcdefghij"}),
        ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "lo"}, "p": "abcdefghij"}),
        ("contentBlockStop", {"contentBlockIndex": 0, "p": "abcdefghijkl"}),
        (
            "contentBlockStart",
            {"contentBlockIndex": 1, "start": {"toolUse": {"toolUseId": "toolu_1", "name": "read"}}, "p": "ab"},
        ),
        ("contentBlockDelta", {"contentBlockIndex": 1, "delta": {"toolUse": {"input": '{"path":'}}, "p": "abcd"}),
        (
            "contentBlockDelta",
            {"contentBlockIndex": 1, "delta": {"toolUse": {"input": '"a.txt"}'}}, "p": "abcdefghijklm"},
        ),
        ("contentBlockStop", {"contentBlockIndex": 1, "p": "abcdefghijkl"}),
        ("messageStop", {"p": "abcdefghijklmnopqrstuvwx", "stopReason": "tool_use"}),
        (
            "metadata",
            {
                "usage": {
                    "inputTokens": 10,
                    "outputTokens": 5,
                    "totalTokens": 19,
                    "cacheReadInputTokens": 4,
                    "cacheWriteInputTokens": 0,
                },
                "metrics": {"latencyMs": 100.0},
                "p": "abcdefghijklmnopqrstuvwxyz",
            },
        ),
    ]
    if sdk_shape:
        events = [(kind, {kind: payload}) for kind, payload in events]
    return events


def converse_response(**overrides: Any) -> dict[str, Any]:
    response: dict[str, Any] = {
        "output": {"message": {"role": "assistant", "content": [{"text": "hi"}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 3, "outputTokens": 1, "totalTokens": 4},
        "metrics": {"latencyMs": 100.0},
    }
    response.update(overrides)
    return response


def unknown_route_envelope() -> dict[str, Any]:
    """What bedrock-runtime answers for an unknown route: HTTP 200 with a coral envelope."""
    return {"Output": {"__type": "com.amazon.coral.service#UnknownOperationException"}, "Version": "1.0"}
