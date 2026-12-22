"""Kitty graphics capability detection and placeholder-cell encoding."""

from __future__ import annotations

import base64
import os
import re
import secrets
import sys
from dataclasses import dataclass
from typing import Callable, Mapping, Optional

TERMINAL_IMAGES_ENV = "KOLEGA_CODE_TERMINAL_IMAGES"
PLACEHOLDER = "\U0010eeee"
DEFAULT_CELL_WIDTH = 9
DEFAULT_CELL_HEIGHT = 18
MAX_GRID_COLUMNS = 32
MAX_GRID_ROWS = 16
MAX_PREVIEW_GRID_COLUMNS = 240
MAX_PREVIEW_GRID_ROWS = 120
_KITTY_MIN_VERSION = (0, 28, 0)
_PROBE_TIMEOUT_S = 0.2
_PROBE_DRAIN_S = 0.02
_PROBE_SEQUENCE = b"\x1b[>0q\x1b_Gi=31,s=1,v=1,a=q,t=d,f=24;AAAA\x1b\\\x1b[c"
_XTVERSION_RE = re.compile(rb"\x1bP>\|(.*?)\x1b\\", re.S)
_GRAPHICS_REPLY_RE = re.compile(rb"\x1b_G(.*?)\x1b\\", re.S)
_PRIMARY_DA_RE = re.compile(rb"\x1b\[\?[0-9;]*c")

_DIACRITICS = (
    0x0305,
    0x030D,
    0x030E,
    0x0310,
    0x0312,
    0x033D,
    0x033E,
    0x033F,
    0x0346,
    0x034A,
    0x034B,
    0x034C,
    0x0350,
    0x0351,
    0x0352,
    0x0357,
    0x035B,
    0x0363,
    0x0364,
    0x0365,
    0x0366,
    0x0367,
    0x0368,
    0x0369,
    0x036A,
    0x036B,
    0x036C,
    0x036D,
    0x036E,
    0x036F,
    0x0483,
    0x0484,
    0x0485,
    0x0486,
    0x0487,
    0x0592,
    0x0593,
    0x0594,
    0x0595,
    0x0597,
    0x0598,
    0x0599,
    0x059C,
    0x059D,
    0x059E,
    0x059F,
    0x05A0,
    0x05A1,
    0x05A8,
    0x05A9,
    0x05AB,
    0x05AC,
    0x05AF,
    0x05C4,
    0x0610,
    0x0611,
    0x0612,
    0x0613,
    0x0614,
    0x0615,
    0x0616,
    0x0617,
    0x0657,
    0x0658,
    0x0659,
    0x065A,
    0x065B,
    0x065D,
    0x065E,
    0x06D6,
    0x06D7,
    0x06D8,
    0x06D9,
    0x06DA,
    0x06DB,
    0x06DC,
    0x06DF,
    0x06E0,
    0x06E1,
    0x06E2,
    0x06E4,
    0x06E7,
    0x06E8,
    0x06EB,
    0x06EC,
    0x0730,
    0x0732,
    0x0733,
    0x0735,
    0x0736,
    0x073A,
    0x073D,
    0x073F,
    0x0740,
    0x0741,
    0x0743,
    0x0745,
    0x0747,
    0x0749,
    0x074A,
    0x07EB,
    0x07EC,
    0x07ED,
    0x07EE,
    0x07EF,
    0x07F0,
    0x07F1,
    0x07F3,
    0x0816,
    0x0817,
    0x0818,
    0x0819,
    0x081B,
    0x081C,
    0x081D,
    0x081E,
    0x081F,
    0x0820,
    0x0821,
    0x0822,
    0x0823,
    0x0825,
    0x0826,
    0x0827,
    0x0829,
    0x082A,
    0x082B,
    0x082C,
    0x082D,
    0x0951,
    0x0953,
    0x0954,
    0x0F82,
    0x0F83,
    0x0F86,
    0x0F87,
    0x135D,
    0x135E,
    0x135F,
    0x17DD,
    0x193A,
    0x1A17,
    0x1A75,
    0x1A76,
    0x1A77,
    0x1A78,
    0x1A79,
    0x1A7A,
    0x1A7B,
    0x1A7C,
    0x1B6B,
    0x1B6D,
    0x1B6E,
    0x1B6F,
    0x1B70,
    0x1B71,
    0x1B72,
    0x1B73,
    0x1CD0,
    0x1CD1,
    0x1CD2,
    0x1CDA,
    0x1CDB,
    0x1CE0,
    0x1DC0,
    0x1DC1,
    0x1DC3,
    0x1DC4,
    0x1DC5,
    0x1DC6,
    0x1DC7,
    0x1DC8,
    0x1DC9,
    0x1DCB,
    0x1DCC,
    0x1DD1,
    0x1DD2,
    0x1DD3,
    0x1DD4,
    0x1DD5,
    0x1DD6,
    0x1DD7,
    0x1DD8,
    0x1DD9,
    0x1DDA,
    0x1DDB,
    0x1DDC,
    0x1DDD,
    0x1DDE,
    0x1DDF,
    0x1DE0,
    0x1DE1,
    0x1DE2,
    0x1DE3,
    0x1DE4,
    0x1DE5,
    0x1DE6,
    0x1DFE,
    0x20D0,
    0x20D1,
    0x20D4,
    0x20D5,
    0x20D6,
    0x20D7,
    0x20DB,
    0x20DC,
    0x20E1,
    0x20E7,
    0x20E9,
    0x20F0,
    0x2CEF,
    0x2CF0,
    0x2CF1,
    0x2DE0,
    0x2DE1,
    0x2DE2,
    0x2DE3,
    0x2DE4,
    0x2DE5,
    0x2DE6,
    0x2DE7,
    0x2DE8,
    0x2DE9,
    0x2DEA,
    0x2DEB,
    0x2DEC,
    0x2DED,
    0x2DEE,
    0x2DEF,
    0x2DF0,
    0x2DF1,
    0x2DF2,
    0x2DF3,
    0x2DF4,
    0x2DF5,
    0x2DF6,
    0x2DF7,
    0x2DF8,
    0x2DF9,
    0x2DFA,
    0x2DFB,
    0x2DFC,
    0x2DFD,
    0x2DFE,
    0x2DFF,
    0xA66F,
    0xA67C,
    0xA67D,
    0xA6F0,
    0xA6F1,
    0xA8E0,
    0xA8E1,
    0xA8E2,
    0xA8E3,
    0xA8E4,
    0xA8E5,
    0xA8E6,
    0xA8E7,
    0xA8E8,
    0xA8E9,
    0xA8EA,
    0xA8EB,
    0xA8EC,
    0xA8ED,
    0xA8EE,
    0xA8EF,
    0xA8F0,
    0xA8F1,
    0xAAB0,
    0xAAB2,
    0xAAB3,
    0xAAB7,
    0xAAB8,
    0xAABE,
    0xAABF,
    0xAAC1,
    0xFE20,
    0xFE21,
    0xFE22,
    0xFE23,
    0xFE24,
    0xFE25,
    0xFE26,
    0x10A0F,
    0x10A38,
    0x1D185,
    0x1D186,
    0x1D187,
    0x1D188,
    0x1D189,
    0x1D1AA,
    0x1D1AB,
    0x1D1AC,
    0x1D1AD,
    0x1D242,
    0x1D243,
    0x1D244,
)


@dataclass(frozen=True)
class TerminalGraphicsSupport:
    enabled: bool
    reason: str
    cell_width: int = DEFAULT_CELL_WIDTH
    cell_height: int = DEFAULT_CELL_HEIGHT


def allocate_image_id(used: set[int] | None = None) -> int:
    blocked = used or set()
    while True:
        candidate = secrets.randbelow(0xFFFFFFFF) + 1
        if candidate not in blocked:
            return candidate


def diacritic_for_index(index: int) -> str:
    if index < 0 or index >= len(_DIACRITICS):
        raise ValueError(f"placeholder index out of range: {index}")
    return chr(_DIACRITICS[index])


def placeholder_cell(image_id: int, row: int, column: int) -> str:
    if not isinstance(image_id, int) or image_id <= 0 or image_id > 0xFFFFFFFF:
        raise ValueError("image_id must fit in a non-zero 32-bit integer")
    if row < 0 or row >= len(_DIACRITICS) or column < 0 or column >= len(_DIACRITICS):
        raise ValueError("placeholder row/column out of range")
    high = (image_id >> 24) & 0xFF
    cell = PLACEHOLDER + diacritic_for_index(row) + diacritic_for_index(column)
    if high:
        cell += diacritic_for_index(high)
    return cell


def placeholder_row(image_id: int, row: int, columns: int, *, visible_columns: int | None = None) -> str:
    if columns <= 0:
        return ""
    count = columns if visible_columns is None else max(0, min(columns, visible_columns))
    return "".join(placeholder_cell(image_id, row, column) for column in range(count))


def image_id_color(image_id: int) -> str:
    low = image_id & 0xFFFFFF
    return f"#{low:06x}"


def sanitize_placeholder_text(text: str, replacement: str = "[image]") -> str:
    if PLACEHOLDER not in text:
        return text
    import unicodedata

    result: list[str] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char != PLACEHOLDER:
            result.append(char)
            index += 1
            continue
        index += 1
        while index < len(text) and unicodedata.category(text[index]).startswith("M"):
            index += 1
        if not result or result[-1] != replacement:
            result.append(replacement)
    return "".join(result)


def encode_kitty_upload(image_id: int, png_bytes: bytes, columns: int, rows: int) -> str:
    if image_id <= 0 or image_id > 0xFFFFFFFF:
        raise ValueError("image_id must fit in a non-zero 32-bit integer")
    if not png_bytes:
        raise ValueError("image payload is empty")
    if columns <= 0 or rows <= 0:
        raise ValueError("image placement must be at least one cell")
    payload = base64.b64encode(png_bytes).decode("ascii")
    chunks = [payload[i : i + 4096] for i in range(0, len(payload), 4096)]
    parts: list[str] = []
    for index, chunk in enumerate(chunks):
        more = 1 if index < len(chunks) - 1 else 0
        if index == 0:
            control = f"a=t,f=100,i={image_id},q=2,m={more}"
        else:
            control = f"m={more}"
        parts.append(f"\x1b_G{control};{chunk}\x1b\\")
    parts.append(f"\x1b_Ga=p,U=1,i={image_id},c={columns},r={rows},q=2\x1b\\")
    return "".join(parts)


def encode_delete_image(image_id: int) -> str:
    if image_id <= 0 or image_id > 0xFFFFFFFF:
        raise ValueError("image_id must fit in a non-zero 32-bit integer")
    return f"\x1b_Ga=d,d=I,i={image_id},q=2\x1b\\"


def _parse_xtversion_name(raw: bytes) -> str:
    match = _XTVERSION_RE.search(raw)
    if match is None:
        return ""
    return match.group(1).decode("utf-8", "replace").strip()


def _terminal_supports_placeholders(name: str) -> tuple[bool, str]:
    normalized = name.strip().lower()
    if normalized == "ghostty" or normalized.startswith("ghostty "):
        return True, "ghostty"
    kitty_version: Optional[str] = None
    if normalized.startswith("kitty(") and ")" in normalized:
        kitty_version = normalized[len("kitty(") : normalized.index(")")]
    elif normalized.startswith("kitty "):
        kitty_version = normalized[len("kitty ") :].split()[0]
    if kitty_version is None:
        return False, normalized or "unknown"
    try:
        version = tuple(int(part) for part in kitty_version.split(".")[:3])
    except ValueError:
        return False, normalized
    padded = version + (0,) * (3 - len(version))
    if padded < _KITTY_MIN_VERSION:
        return False, f"kitty {kitty_version}"
    return True, f"kitty {kitty_version}"


def evaluate_probe_replies(raw: bytes) -> tuple[bool, str]:
    if not raw:
        return False, "terminal graphics probe timed out"
    if _PRIMARY_DA_RE.search(raw) is None:
        return False, "terminal graphics probe did not finish"
    graphics_ok = False
    for match in _GRAPHICS_REPLY_RE.finditer(raw):
        body = match.group(1)
        if b"OK" not in body:
            continue
        id_match = re.search(rb"(?:^|[,;])i=(\d+)", body)
        if id_match is not None and id_match.group(1) != b"31":
            continue
        graphics_ok = True
        break
    if not graphics_ok:
        return False, "terminal did not confirm kitty graphics"
    name = _parse_xtversion_name(raw)
    if not name:
        return False, "terminal did not report XTVERSION"
    supported, label = _terminal_supports_placeholders(name)
    if not supported:
        return False, f"terminal {label} is not verified for placeholder images"
    return True, f"kitty graphics on {label}"


def _env_flag(env: Mapping[str, str]) -> str:
    return env.get(TERMINAL_IMAGES_ENV, "").strip().lower()


def _candidate_terminal(env: Mapping[str, str]) -> bool:
    term = env.get("TERM", "").lower()
    program = env.get("TERM_PROGRAM", "").lower()
    if program == "ghostty" or "ghostty" in term:
        return True
    if env.get("KITTY_WINDOW_ID") or "kitty" in term:
        return True
    return False


def _terminal_cell_pixels() -> tuple[int, int] | None:
    if os.name != "posix":
        return None
    try:
        import fcntl
        import struct
        import termios

        fd = os.open("/dev/tty", os.O_RDONLY)
        try:
            packed = fcntl.ioctl(fd, termios.TIOCGWINSZ, b"\0" * 8)
            _rows, _cols, width_px, height_px = struct.unpack("HHHH", packed)
            cols, rows = os.get_terminal_size(fd)
        finally:
            os.close(fd)
        if width_px > 0 and height_px > 0 and cols > 0 and rows > 0:
            return max(1, width_px // cols), max(1, height_px // rows)
    except (OSError, ValueError, ImportError, AttributeError):
        return None
    return None


def _probe_terminal_replies(timeout: float = _PROBE_TIMEOUT_S) -> bytes:
    if os.name != "posix":
        return b""
    try:
        import select
        import termios
        import time
        import tty

        fd = os.open("/dev/tty", os.O_RDWR | os.O_NOCTTY)
    except (OSError, ImportError):
        return b""
    saved = None
    try:
        saved = termios.tcgetattr(fd)
        tty.setraw(fd)
        os.write(fd, _PROBE_SEQUENCE)
        chunks: list[bytes] = []
        data = b""
        deadline = time.monotonic() + timeout
        saw_da = False
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            wait = remaining if not saw_da else min(remaining, _PROBE_DRAIN_S)
            ready, _, _ = select.select([fd], [], [], wait)
            if not ready:
                break
            chunk = os.read(fd, 4096)
            if not chunk:
                break
            chunks.append(chunk)
            data = b"".join(chunks)
            if not saw_da and _PRIMARY_DA_RE.search(data):
                saw_da = True
                deadline = min(deadline, time.monotonic() + _PROBE_DRAIN_S)
        return data
    except (OSError, ValueError):
        return b""
    finally:
        if saved is not None:
            try:
                termios.tcsetattr(fd, termios.TCSADRAIN, saved)
            except (OSError, ValueError):
                pass
        try:
            os.close(fd)
        except OSError:
            pass


def detect_terminal_graphics(
    env: Mapping[str, str] | None = None,
    *,
    probe: Callable[[], bytes] | None = None,
    is_tty: bool | None = None,
    cell_pixels: tuple[int, int] | None = None,
) -> TerminalGraphicsSupport:
    environment = os.environ if env is None else env
    mode = _env_flag(environment)
    if mode in {"0", "false", "off", "no"}:
        return TerminalGraphicsSupport(False, f"disabled by {TERMINAL_IMAGES_ENV}")
    tty = (sys.stdin.isatty() and sys.stdout.isatty()) if is_tty is None else is_tty
    if not tty:
        return TerminalGraphicsSupport(False, "not an interactive terminal")
    if environment.get("TMUX") or environment.get("STY"):
        return TerminalGraphicsSupport(False, "multiplexer passthrough is not supported")
    forced = mode in {"1", "true", "on", "yes"}
    if not forced and not _candidate_terminal(environment):
        return TerminalGraphicsSupport(False, "terminal is not a verified placeholder terminal")
    pixels = cell_pixels or _terminal_cell_pixels()
    cell_width, cell_height = pixels if pixels else (DEFAULT_CELL_WIDTH, DEFAULT_CELL_HEIGHT)
    if forced:
        return TerminalGraphicsSupport(True, f"forced by {TERMINAL_IMAGES_ENV}", cell_width, cell_height)
    raw = (probe or _probe_terminal_replies)()
    enabled, reason = evaluate_probe_replies(raw)
    return TerminalGraphicsSupport(enabled, reason, cell_width, cell_height)
