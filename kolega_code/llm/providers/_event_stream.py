"""Decoder for the `application/vnd.amazon.eventstream` wire format used by Bedrock `ConverseStream`.

Spec: https://smithy.io/2.0/aws/amazon-eventstream.html
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from uuid import UUID

_PRELUDE = struct.Struct(">III")
_CRC = struct.Struct(">I")
_PRELUDE_CRC_OFFSET = 8
_TOTAL_OVERHEAD = 16
_MAX_TOTAL_LENGTH = 64 * 1024 * 1024
_U16 = struct.Struct(">H")
_I8 = struct.Struct(">b")
_I16 = struct.Struct(">h")
_I32 = struct.Struct(">i")
_I64 = struct.Struct(">q")


class EventStreamDecodeError(ValueError):
    """The stream is corrupt or malformed; the spec requires terminating it rather than resyncing."""


@dataclass(frozen=True, slots=True)
class Event:
    headers: dict[str, bool | int | bytes | str]
    payload: bytes

    @property
    def event_type(self) -> str | None:
        return self._string_header(":event-type")

    @property
    def message_type(self) -> str | None:
        return self._string_header(":message-type")

    @property
    def exception_type(self) -> str | None:
        return self._string_header(":exception-type")

    def _string_header(self, name: str) -> str | None:
        value = self.headers.get(name)
        return value if isinstance(value, str) else None


def _utf8(raw: bytes) -> str:
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise EventStreamDecodeError("header is not valid UTF-8") from exc


def _take(block: bytes, pos: int, size: int) -> bytes:
    if pos + size > len(block):
        raise EventStreamDecodeError(f"truncated header: {size} byte(s) needed at offset {pos} of the headers block")
    return block[pos : pos + size]


def _decode_value(block: bytes, pos: int, value_type: int) -> tuple[bool | int | bytes | str, int]:
    match value_type:
        case 0:
            return True, pos
        case 1:
            return False, pos
        case 2:
            return _I8.unpack(_take(block, pos, 1))[0], pos + 1
        case 3:
            return _I16.unpack(_take(block, pos, 2))[0], pos + 2
        case 4:
            return _I32.unpack(_take(block, pos, 4))[0], pos + 4
        case 5 | 8:
            return _I64.unpack(_take(block, pos, 8))[0], pos + 8
        case 6 | 7:
            (length,) = _U16.unpack(_take(block, pos, 2))
            raw = _take(block, pos + 2, length)
            return (_utf8(raw) if value_type == 7 else raw), pos + 2 + length
        case 9:
            return str(UUID(bytes=_take(block, pos, 16))), pos + 16
        case _:
            raise EventStreamDecodeError(f"unknown header value type {value_type} at offset {pos} of the headers block")


def _decode_headers(block: bytes) -> dict[str, bool | int | bytes | str]:
    headers: dict[str, bool | int | bytes | str] = {}
    pos = 0
    while pos < len(block):
        type_pos = pos + 1 + block[pos]
        if type_pos >= len(block):
            raise EventStreamDecodeError(f"truncated header at offset {pos} of the headers block")
        name = _utf8(block[pos + 1 : type_pos])
        value, pos = _decode_value(block, type_pos + 1, block[type_pos])
        headers[name] = value
    return headers


def _decode_frame(frame: bytes) -> Event:
    (message_crc,) = _CRC.unpack_from(frame, len(frame) - _CRC.size)
    if zlib.crc32(memoryview(frame)[: -_CRC.size]) != message_crc:
        raise EventStreamDecodeError("message CRC mismatch")
    headers_length = _PRELUDE.unpack_from(frame)[1]
    headers_end = _PRELUDE.size + headers_length
    return Event(
        headers=_decode_headers(frame[_PRELUDE.size : headers_end]),
        payload=frame[headers_end : len(frame) - _CRC.size],
    )


class EventStreamDecoder:
    def __init__(self) -> None:
        self._buffer: bytearray = bytearray()

    def feed(self, chunk: bytes) -> list[Event]:
        self._buffer += chunk
        events: list[Event] = []
        while len(self._buffer) >= _PRELUDE.size:
            total_length, headers_length, prelude_crc = _PRELUDE.unpack_from(self._buffer)
            if zlib.crc32(self._buffer[:_PRELUDE_CRC_OFFSET]) != prelude_crc:
                raise EventStreamDecodeError("prelude CRC mismatch")
            if total_length < _TOTAL_OVERHEAD:
                raise EventStreamDecodeError(
                    f"total_length {total_length} is shorter than the {_TOTAL_OVERHEAD}-byte framing"
                )
            if total_length > _MAX_TOTAL_LENGTH:
                raise EventStreamDecodeError(f"total_length {total_length} exceeds the {_MAX_TOTAL_LENGTH}-byte cap")
            if headers_length > total_length - _TOTAL_OVERHEAD:
                raise EventStreamDecodeError(
                    f"headers_length {headers_length} exceeds the payload space of a {total_length}-byte frame"
                )
            if len(self._buffer) < total_length:
                break
            event = _decode_frame(bytes(memoryview(self._buffer)[:total_length]))
            del self._buffer[:total_length]
            events.append(event)
        return events

    @property
    def incomplete(self) -> bool:
        return bool(self._buffer)
