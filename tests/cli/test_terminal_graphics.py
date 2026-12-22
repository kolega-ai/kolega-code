"""Terminal graphics protocol and capability detection tests."""

from __future__ import annotations

import base64

import pytest

from kolega_code.cli.tui.terminal_graphics import (
    PLACEHOLDER,
    TerminalGraphicsSupport,
    detect_terminal_graphics,
    diacritic_for_index,
    encode_delete_image,
    encode_kitty_upload,
    evaluate_probe_replies,
    image_id_color,
    placeholder_cell,
    placeholder_row,
    sanitize_placeholder_text,
)

_GHOSTTY_PROBE = b"\x1bP>|ghostty 1.3.1\x1b\\\x1b_Gi=31;OK\x1b\\\x1b[?62;c"
_KITTY_PROBE = b"\x1bP>|kitty(0.31.0)\x1b\\\x1b_Gi=31;OK\x1b\\\x1b[?62;c"


def test_evaluate_probe_accepts_ghostty_and_modern_kitty() -> None:
    assert evaluate_probe_replies(_GHOSTTY_PROBE) == (True, "kitty graphics on ghostty")
    assert evaluate_probe_replies(_KITTY_PROBE) == (True, "kitty graphics on kitty 0.31.0")


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        b"\x1bP>|ghostty 1.3.1\x1b\\\x1b[?62;c",
        b"\x1bP>|kitty(0.27.0)\x1b\\\x1b_Gi=31;OK\x1b\\\x1b[?62;c",
        b"\x1bP>|iTerm2 3.5.11\x1b\\\x1b_GOK\x1b\\\x1b[?62;c",
        b"\x1bP>|libghostty\x1b\\\x1b_Gi=31;OK\x1b\\\x1b[?62;c",
        b"\x1bP>|kitty(0.31.0)\x1b\\\x1b_Gi=31;OK\x1b\\",
    ],
)
def test_evaluate_probe_rejects_unknown_or_unconfirmed_terminals(raw: bytes) -> None:
    enabled, _reason = evaluate_probe_replies(raw)
    assert not enabled


def test_detection_skips_probe_for_other_terminals_and_multiplexers() -> None:
    calls: list[bool] = []

    def probe() -> bytes:
        calls.append(True)
        return _GHOSTTY_PROBE

    other = detect_terminal_graphics({"TERM": "xterm-256color"}, probe=probe, is_tty=True, cell_pixels=(9, 18))
    assert not other.enabled
    assert calls == []

    tmux = detect_terminal_graphics(
        {"TERM": "xterm-ghostty", "TERM_PROGRAM": "ghostty", "TMUX": "1"},
        probe=probe,
        is_tty=True,
        cell_pixels=(9, 18),
    )
    assert not tmux.enabled
    assert calls == []


def test_detection_requires_a_tty_and_parses_candidate_probe() -> None:
    assert not detect_terminal_graphics({"TERM": "xterm-ghostty"}, probe=lambda: _GHOSTTY_PROBE, is_tty=False).enabled
    support = detect_terminal_graphics(
        {"TERM": "xterm-ghostty", "TERM_PROGRAM": "ghostty"},
        probe=lambda: _GHOSTTY_PROBE,
        is_tty=True,
        cell_pixels=(10, 20),
    )
    assert support == TerminalGraphicsSupport(True, "kitty graphics on ghostty", 10, 20)


def test_detection_env_override_can_force_or_disable() -> None:
    assert not detect_terminal_graphics(
        {"TERM": "xterm-ghostty", "KOLEGA_CODE_TERMINAL_IMAGES": "0"}, probe=lambda: _GHOSTTY_PROBE, is_tty=True
    ).enabled
    forced = detect_terminal_graphics(
        {"TERM": "xterm-256color", "KOLEGA_CODE_TERMINAL_IMAGES": "1"}, probe=lambda: b"", is_tty=True
    )
    assert forced.enabled
    assert "forced" in forced.reason
    assert not detect_terminal_graphics(
        {"TERM": "xterm-256color", "KOLEGA_CODE_TERMINAL_IMAGES": "1"}, probe=lambda: b"", is_tty=False
    ).enabled


def test_placeholder_cells_encode_id_row_column_and_high_byte() -> None:
    low = 0x123456
    assert image_id_color(low) == "#123456"
    assert placeholder_cell(low, 0, 0) == PLACEHOLDER + diacritic_for_index(0) + diacritic_for_index(0)
    full = 0x01000002
    cell = placeholder_cell(full, 3, 7)
    assert cell.startswith(PLACEHOLDER)
    assert cell.endswith(diacritic_for_index(1))
    assert placeholder_row(1, 2, 4) == "".join(placeholder_cell(1, 2, col) for col in range(4))
    assert placeholder_row(1, 2, 4, visible_columns=2) == "".join(placeholder_cell(1, 2, col) for col in range(2))
    with pytest.raises(ValueError):
        placeholder_cell(0, 0, 0)
    with pytest.raises(ValueError):
        placeholder_cell(1, 0, 999)


def test_kitty_upload_chunks_payload_and_uses_one_virtual_placement() -> None:
    payload = bytes(range(256)) * 20
    encoded = encode_kitty_upload(7, payload, 12, 4)
    raw = encoded.encode("ascii")
    chunks = raw.split(b"\x1b_G")[1:]
    assert len(chunks) > 1
    transfers = chunks[:-1]
    payloads = []
    for index, chunk in enumerate(transfers):
        body = chunk.split(b"\x1b\\", 1)[0]
        control, _sep, data = body.partition(b";")
        expected_more = b"m=1" if index < len(transfers) - 1 else b"m=0"
        assert expected_more in control
        payloads.append(data)
        assert len(data) <= 4096
        assert len(data) % 4 == 0
    placement = chunks[-1].split(b"\x1b\\", 1)[0]
    assert b"a=p,U=1" in placement
    assert b"c=12" in placement and b"r=4" in placement
    assert b"q=2" in placement
    decoded = base64.b64decode(b"".join(payloads), validate=True)
    assert decoded == payload
    assert encode_delete_image(7) == "\x1b_Ga=d,d=I,i=7,q=2\x1b\\"


def test_sanitize_placeholder_text_collapses_runs() -> None:
    value = "a" + placeholder_row(1, 0, 3) + "b" + placeholder_cell(1, 1, 2) + "c"
    assert sanitize_placeholder_text(value) == "a[image]b[image]c"
    assert sanitize_placeholder_text("plain") == "plain"
