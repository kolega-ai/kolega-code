"""Capture Playwright API-call stacks without ``inspect.stack``.

Playwright records the caller's stack on every public API call so a timeout or
protocol error can name the call and point at the test that made it. Its
``Connection.wrap_api_call`` does that with ``inspect.stack(0)``, which builds a
``FrameInfo`` for every frame and resolves a module and source position for
each. In ``tests/web`` that bookkeeping was ~30% of the suite's CPU time: a
sampled profile of the 801-test directory put ``inspect.getmodule``,
``_get_code_position`` and the traceback helpers above every application
function, because a player test makes hundreds of ``Locator``/``Frame`` calls.

``sys._getframe`` walks the same frames and reads ``f_code``/``f_lineno``
directly, which is what the parsed result actually needs. This module installs
an equivalent ``wrap_api_call`` for the browser tests only; it keeps the same
context-variable lifetime and the same ``frames``/``apiName`` payload, so
Playwright's error rewrite and call log still name the public API (for example
``Locator.click``) and the first user frame. Installation is best-effort: if a
future Playwright release no longer exposes this method, the stock
implementation stays in place and the tests simply pay its cost again.

``playwright==1.59.0`` is pinned in ``pyproject.toml``; re-check the wrapper
against ``playwright/_impl/_connection.py`` when that pin moves.
``KOLEGA_TEST_FAST_PLAYWRIGHT_STACKS=0`` leaves the stock wrapper in place for
an A/B comparison or when debugging Playwright's own call-stack capture.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import playwright as _playwright
from playwright._impl import _connection, _impl_to_api_mapping
from playwright._impl._errors import rewrite_error

# The stock extractor drops frames from this module: they sit between the
# public async wrapper and the implementation and would otherwise become the
# reported API name.
_IMPL_TO_API_GLUE = _impl_to_api_mapping.__file__
_PLAYWRIGHT_ROOT = str(Path(_playwright.__file__).parents[0])


def _parsed_stack(is_internal: bool, title: str | None) -> dict[str, Any]:
    frames: list[dict[str, Any]] = []
    api_name = ""
    last_internal_name = ""
    last_internal_frame: Any = None
    # Skip this helper and `_wrap_api_call` so neither is reported as user code.
    frame = sys._getframe(2)
    while frame is not None:
        filename = frame.f_code.co_filename
        if filename != _IMPL_TO_API_GLUE:
            internal = filename.startswith(_PLAYWRIGHT_ROOT)
            name = frame.f_code.co_name
            if internal:
                last_internal_name = name
                last_internal_frame = frame
            else:
                frames.append({"file": filename, "line": frame.f_lineno, "column": 0, "function": name})
                if last_internal_frame is not None and not api_name:
                    owner = last_internal_frame.f_locals.get("self")
                    prefix = type(owner).__name__ + "." if owner is not None else ""
                    api_name = prefix + last_internal_name
                    last_internal_frame = None
        frame = frame.f_back
    if not api_name:
        api_name = last_internal_name
    return {"frames": frames, "apiName": "" if is_internal else api_name, "title": title}


async def _wrap_api_call(
    self: Any,
    cb: Callable[[], Any],
    is_internal: bool = False,
    title: str | None = None,
) -> Any:
    if self._api_zone.get():
        return await cb()
    parsed = _parsed_stack(is_internal, title)
    self._api_zone.set(parsed)
    try:
        return await cb()
    except Exception as error:
        raise rewrite_error(error, f"{parsed['apiName']}: {error}") from None
    finally:
        self._api_zone.set(None)


def install() -> None:
    """Replace the async wrapper when the pinned implementation exposes it."""
    # Escape hatch for comparing against stock Playwright or debugging its call
    # stack capture; the cached browser fixtures keep the install per process.
    if os.environ.get("KOLEGA_TEST_FAST_PLAYWRIGHT_STACKS", "1") == "0":
        return
    connection = getattr(_connection, "Connection", None)
    if connection is None or not hasattr(connection, "wrap_api_call"):
        return
    if getattr(connection, "_kolega_fast_stacks", False):
        return
    connection.wrap_api_call = _wrap_api_call  # pyright: ignore[reportAttributeAccessIssue]
    connection._kolega_fast_stacks = True  # pyright: ignore[reportAttributeAccessIssue]
