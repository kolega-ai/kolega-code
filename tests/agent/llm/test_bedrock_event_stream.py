"""Tests for the `application/vnd.amazon.eventstream` frame decoder."""

import json
import struct
import zlib
from uuid import UUID

import pytest

from kolega_code.llm.providers._event_stream import Event, EventStreamDecodeError, EventStreamDecoder

_Header = tuple[str, int, bytes]

_STRING = 7
_UUID = "123e4567-e89b-12d3-a456-426614174000"
_MAX_TOTAL_LENGTH = 64 * 1024 * 1024


def _string_header(name: str, value: str) -> _Header:
    encoded = value.encode()
    return name, _STRING, struct.pack(">H", len(encoded)) + encoded


def _encode_headers(headers: list[_Header]) -> bytes:
    return b"".join(
        struct.pack("B", len(name.encode())) + name.encode() + struct.pack("B", value_type) + value
        for name, value_type, value in headers
    )


def _encode_frame(
    headers: bytes,
    payload: bytes = b"",
    *,
    total_length: int | None = None,
    headers_length: int | None = None,
    prelude_crc: int | None = None,
    message_crc: int | None = None,
) -> bytes:
    total = 16 + len(headers) + len(payload) if total_length is None else total_length
    prelude = struct.pack(">II", total, len(headers) if headers_length is None else headers_length)
    prelude += struct.pack(">I", zlib.crc32(prelude) if prelude_crc is None else prelude_crc)
    body = prelude + headers + payload
    return body + struct.pack(">I", zlib.crc32(body) if message_crc is None else message_crc)


_DELTA_HEADERS = [
    _string_header(":message-type", "event"),
    _string_header(":event-type", "contentBlockDelta"),
    _string_header(":content-type", "application/json"),
]
_DELTA_PAYLOAD = b'{"delta":{"text":"Hi"}}'
_DELTA_EVENT = Event(
    headers={
        ":message-type": "event",
        ":event-type": "contentBlockDelta",
        ":content-type": "application/json",
    },
    payload=_DELTA_PAYLOAD,
)
_FRAME_A = _encode_frame(_encode_headers(_DELTA_HEADERS), _DELTA_PAYLOAD)
_FRAME_B = _encode_frame(_encode_headers([_string_header(":message-type", "event")]), b"")
_FRAME_B_EVENT = Event(headers={":message-type": "event"}, payload=b"")
_STREAM = _FRAME_A + _FRAME_B


def test_single_frame() -> None:
    decoder = EventStreamDecoder()
    assert decoder.feed(_FRAME_A) == [_DELTA_EVENT]
    assert decoder.incomplete is False


def test_minimal_frame_has_no_headers_and_empty_payload() -> None:
    assert EventStreamDecoder().feed(_encode_frame(b"", b"")) == [Event(headers={}, payload=b"")]


@pytest.mark.parametrize("split", range(len(_STREAM) + 1))
def test_two_frames_split_at_every_byte_boundary(split: int) -> None:
    decoder = EventStreamDecoder()
    assert decoder.incomplete is False

    first = decoder.feed(_STREAM[:split])

    at_frame_boundary = split in (0, len(_FRAME_A), len(_STREAM))
    assert decoder.incomplete is (not at_frame_boundary)
    expected_first = 2 if split == len(_STREAM) else 1 if split >= len(_FRAME_A) else 0
    assert len(first) == expected_first

    second = decoder.feed(_STREAM[split:])

    assert decoder.incomplete is False
    assert first + second == [_DELTA_EVENT, _FRAME_B_EVENT]


def test_frames_reassembled_from_single_bytes() -> None:
    decoder = EventStreamDecoder()
    events: list[Event] = []
    for index, byte in enumerate(_STREAM):
        events.extend(decoder.feed(bytes([byte])))
        fed = index + 1
        assert decoder.incomplete is (fed != len(_FRAME_A) and fed != len(_STREAM))
    assert events == [_DELTA_EVENT, _FRAME_B_EVENT]


def test_multiple_frames_in_one_chunk() -> None:
    payloads = [b"one", b"", b"three", b"four", b"five"]
    stream = b"".join(_encode_frame(b"", payload) for payload in payloads)
    decoder = EventStreamDecoder()
    events = decoder.feed(stream)
    assert [event.payload for event in events] == payloads
    assert decoder.incomplete is False


_ALL_VALUE_TYPES: list[_Header] = [
    ("on", 0, b""),
    ("off", 1, b""),
    ("byte-min", 2, struct.pack(">b", -128)),
    ("byte-max", 2, struct.pack(">b", 127)),
    ("short-min", 3, struct.pack(">h", -32768)),
    ("short-max", 3, struct.pack(">h", 32767)),
    ("int-min", 4, struct.pack(">i", -2147483648)),
    ("int-max", 4, struct.pack(">i", 2147483647)),
    ("long-min", 5, struct.pack(">q", -(2**63))),
    ("long-max", 5, struct.pack(">q", 2**63 - 1)),
    ("blob", 6, struct.pack(">H", 5) + b"\x00\xff\x01\r\n"),
    ("empty-blob", 6, struct.pack(">H", 0)),
    ("text", 7, struct.pack(">H", 6) + "héllo".encode()),
    ("empty-text", 7, struct.pack(">H", 0)),
    ("timestamp", 8, struct.pack(">q", 1_700_000_000_123)),
    ("uuid", 9, UUID(_UUID).bytes),
]
_EXPECTED_ALL_VALUE_TYPES = {
    "on": True,
    "off": False,
    "byte-min": -128,
    "byte-max": 127,
    "short-min": -32768,
    "short-max": 32767,
    "int-min": -2147483648,
    "int-max": 2147483647,
    "long-min": -(2**63),
    "long-max": 2**63 - 1,
    "blob": b"\x00\xff\x01\r\n",
    "empty-blob": b"",
    "text": "héllo",
    "empty-text": "",
    "timestamp": 1_700_000_000_123,
    "uuid": _UUID,
}


def test_every_header_value_type_decodes_to_its_python_value() -> None:
    frame = _encode_frame(_encode_headers(_ALL_VALUE_TYPES), b"p")
    (event,) = EventStreamDecoder().feed(frame)
    assert event.headers == _EXPECTED_ALL_VALUE_TYPES
    assert event.payload == b"p"

    headers = event.headers
    assert [type(headers[key]) for key in ("on", "off")] == [bool, bool]
    int_keys = ("byte-min", "short-max", "int-min", "long-max", "timestamp")
    assert [type(headers[key]) for key in int_keys] == [int] * len(int_keys)
    assert [type(headers[key]) for key in ("blob", "text", "uuid")] == [bytes, str, str]


def test_every_header_value_type_reassembled_from_single_bytes() -> None:
    frame = _encode_frame(_encode_headers(_ALL_VALUE_TYPES), b"p")
    decoder = EventStreamDecoder()
    events: list[Event] = []
    for byte in frame:
        events.extend(decoder.feed(bytes([byte])))
    assert decoder.incomplete is False
    assert events == [Event(headers=_EXPECTED_ALL_VALUE_TYPES, payload=b"p")]


def test_empty_payload() -> None:
    (event,) = EventStreamDecoder().feed(_FRAME_B)
    assert event.payload == b""
    assert event.headers == {":message-type": "event"}


def test_headers_filling_the_whole_frame_leave_an_empty_payload() -> None:
    headers = _encode_headers([_string_header(":message-type", "event")])
    frame = _encode_frame(headers, b"")
    assert len(frame) == 16 + len(headers)
    (event,) = EventStreamDecoder().feed(frame)
    assert event.headers == {":message-type": "event"}
    assert event.payload == b""


def test_prelude_crc_mismatch_raises_before_the_frame_is_complete() -> None:
    assert issubclass(EventStreamDecodeError, ValueError)
    corrupt = bytearray(_FRAME_A)
    corrupt[8] ^= 0xFF
    corrupt = bytes(corrupt)

    decoder = EventStreamDecoder()
    with pytest.raises(EventStreamDecodeError, match="prelude CRC"):
        decoder.feed(corrupt[:12])
    with pytest.raises(EventStreamDecodeError, match="prelude CRC"):
        decoder.feed(corrupt[12:])


def test_message_crc_mismatch() -> None:
    corrupt = bytearray(_FRAME_A)
    corrupt[-5] ^= 0xFF
    decoder = EventStreamDecoder()
    with pytest.raises(EventStreamDecodeError, match="message CRC"):
        decoder.feed(bytes(corrupt))
    with pytest.raises(EventStreamDecodeError, match="message CRC"):
        decoder.feed(b"")


def test_truncated_frame_is_decoded_once_the_rest_arrives() -> None:
    decoder = EventStreamDecoder()
    for cut in (1, 11, 12, len(_FRAME_A) // 2, len(_FRAME_A) - 1):
        assert decoder.feed(_FRAME_A[:cut]) == []
        assert decoder.incomplete is True
        assert decoder.feed(_FRAME_A[cut:]) == [_DELTA_EVENT]
        assert decoder.incomplete is False


def test_truncated_variable_length_header_value_raises() -> None:
    headers = _encode_headers([(":event-type", _STRING, struct.pack(">H", 20) + b"short")])
    with pytest.raises(EventStreamDecodeError, match="truncated header"):
        EventStreamDecoder().feed(_encode_frame(headers, b""))


def test_truncated_fixed_width_header_value_raises() -> None:
    with pytest.raises(EventStreamDecodeError, match="truncated header"):
        EventStreamDecoder().feed(_encode_frame(_encode_headers([("int", 4, b"\x00\x00")]), b""))


def test_truncated_header_name_raises() -> None:
    headers = _encode_headers([_string_header(":message-type", "event")])[:-3]
    with pytest.raises(EventStreamDecodeError, match="truncated header"):
        EventStreamDecoder().feed(_encode_frame(headers, b""))


def test_trailing_partial_header_block_raises() -> None:
    headers = _encode_headers([_string_header(":message-type", "event")]) + b"\x03"
    with pytest.raises(EventStreamDecodeError, match="truncated header"):
        EventStreamDecoder().feed(_encode_frame(headers, b""))


def test_unknown_header_value_type_raises() -> None:
    headers = _encode_headers([_string_header(":message-type", "event"), ("x", 10, b"")])
    with pytest.raises(EventStreamDecodeError, match="unknown header value type 10"):
        EventStreamDecoder().feed(_encode_frame(headers, b""))


def test_invalid_utf8_header_raises_decode_error_not_unicode_error() -> None:
    headers = _encode_headers([("bad", _STRING, struct.pack(">H", 1) + b"\xff")])
    with pytest.raises(EventStreamDecodeError, match="UTF-8"):
        EventStreamDecoder().feed(_encode_frame(headers, b""))


@pytest.mark.parametrize("total_length", [_MAX_TOTAL_LENGTH + 1, 0xFFFFFFFF])
def test_total_length_above_the_cap_raises(total_length: int) -> None:
    with pytest.raises(EventStreamDecodeError, match="exceeds"):
        EventStreamDecoder().feed(_encode_frame(b"", b"", total_length=total_length))


def test_total_length_at_the_cap_is_buffered_not_rejected() -> None:
    decoder = EventStreamDecoder()
    assert decoder.feed(_encode_frame(b"", b"", total_length=_MAX_TOTAL_LENGTH)) == []
    assert decoder.incomplete is True


@pytest.mark.parametrize("total_length", [0, 15])
def test_total_length_below_the_framing_overhead_raises(total_length: int) -> None:
    with pytest.raises(EventStreamDecodeError, match="shorter"):
        EventStreamDecoder().feed(_encode_frame(b"", b"", total_length=total_length))


def test_headers_length_larger_than_the_frame_raises() -> None:
    with pytest.raises(EventStreamDecodeError, match="headers_length 1"):
        EventStreamDecoder().feed(_encode_frame(b"", b"", headers_length=1))


def test_incomplete_flag_tracks_buffered_bytes() -> None:
    decoder = EventStreamDecoder()
    assert decoder.incomplete is False
    assert decoder.feed(b"") == []
    assert decoder.incomplete is False
    assert decoder.feed(_STREAM[:5]) == []
    assert decoder.incomplete is True
    assert decoder.feed(_STREAM[5:]) == [_DELTA_EVENT, _FRAME_B_EVENT]
    assert decoder.incomplete is False


def test_protocol_header_properties_for_an_event() -> None:
    (event,) = EventStreamDecoder().feed(_FRAME_A)
    assert event.event_type == "contentBlockDelta"
    assert event.message_type == "event"
    assert event.exception_type is None


def test_protocol_header_properties_for_a_modeled_exception() -> None:
    headers = _encode_headers(
        [
            _string_header(":message-type", "exception"),
            _string_header(":exception-type", "validationException"),
            _string_header(":content-type", "application/json"),
        ]
    )
    (event,) = EventStreamDecoder().feed(_encode_frame(headers, b'{"message":"bad"}'))
    assert event.message_type == "exception"
    assert event.exception_type == "validationException"
    assert event.event_type is None


def test_protocol_header_properties_are_none_when_absent() -> None:
    headers = _encode_headers([_string_header("x", "y")])
    (event,) = EventStreamDecoder().feed(_encode_frame(headers, b""))
    assert event.headers == {"x": "y"}
    assert event.event_type is None
    assert event.message_type is None
    assert event.exception_type is None


_BEDROCK_SEQUENCE: list[tuple[str, dict[str, object]]] = [
    ("messageStart", {"role": "assistant"}),
    ("contentBlockDelta", {"delta": {"text": "Let me check the weather."}, "contentBlockIndex": 0}),
    (
        "contentBlockStart",
        {"start": {"toolUse": {"toolUseId": "tooluse_ZXZm4Yv3N0", "name": "get_weather"}}, "contentBlockIndex": 1},
    ),
    ("contentBlockDelta", {"delta": {"toolUse": {"input": '{"city":"Paris"}'}}, "contentBlockIndex": 1}),
    ("contentBlockStop", {"contentBlockIndex": 1}),
    ("messageStop", {"stopReason": "tool_use", "additionalModelResponseFields": {}}),
    (
        "metadata",
        {"usage": {"inputTokens": 21, "outputTokens": 18, "totalTokens": 39}, "metrics": {"latencyMs": 412}},
    ),
]


def _bedrock_frame(event_type: str, body: dict[str, object]) -> bytes:
    headers = _encode_headers(
        [
            _string_header(":message-type", "event"),
            _string_header(":event-type", event_type),
            _string_header(":content-type", "application/json"),
        ]
    )
    return _encode_frame(headers, json.dumps(body).encode("utf-8"))


def test_bedrock_converse_stream_sequence() -> None:
    frames = [_bedrock_frame(event_type, body) for event_type, body in _BEDROCK_SEQUENCE]
    stream = b"".join(frames)

    decoder = EventStreamDecoder()
    events: list[Event] = []
    cuts = [0, frames[0].index(b"assistant") + 1, len(frames[0]) + len(frames[1]) // 2, len(stream) - 1, len(stream)]
    for start, end in zip(cuts, cuts[1:]):
        events.extend(decoder.feed(stream[start:end]))
    assert decoder.incomplete is False

    assert [event.event_type for event in events] == [event_type for event_type, _ in _BEDROCK_SEQUENCE]
    assert all(event.message_type == "event" for event in events)
    assert all(event.exception_type is None for event in events)
    assert all(event.headers[":content-type"] == "application/json" for event in events)
    assert [json.loads(event.payload) for event in events] == [body for _, body in _BEDROCK_SEQUENCE]
