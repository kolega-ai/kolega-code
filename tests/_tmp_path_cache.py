"""Cache pytest's numbered ``tmp_path`` directories instead of rescanning the basetemp.

``TempPathFactory.mktemp`` calls ``_pytest.pathlib.make_numbered_dir``, which
scans every entry in the session basetemp for each ``tmp_path`` request to find
the highest existing suffix for its prefix. The autouse ``isolated_temp_dir``
fixture requests ``tmp_path`` for every test, so the directory grows with the
suite and the scans become quadratic: ~12 s of a ~214 s ``tests/agent`` run.

The session basetemp belongs to this process: xdist gives every worker its own
directory and wipes it at startup, and directories are only added through
``TempPathFactory.mktemp``. An in-memory sorted index of the entries seen at
first use plus the directories created afterwards therefore yields the same
"max existing suffix + 1" numbering and ``<prefix>current`` symlink without
rescanning the directory.
"""

from __future__ import annotations

import bisect
import os
from collections.abc import Callable
from pathlib import Path

from _pytest.pathlib import _force_symlink, parse_num
from _pytest.tmpdir import TempPathFactory

_OriginalMktemp = Callable[..., Path]

_original_mktemp: _OriginalMktemp = TempPathFactory.mktemp
_indexes: dict[Path, list[tuple[str, str]]] = {}
_installed = False


def _index_for(root: Path) -> list[tuple[str, str]]:
    entries = _indexes.get(root)
    if entries is None:
        with os.scandir(root) as scan:
            entries = sorted((entry.name.lower(), entry.name) for entry in scan)
        _indexes[root] = entries
    return entries


def _record(root: Path, name: str) -> None:
    entries = _indexes.get(root)
    if entries is not None:
        bisect.insort(entries, (name.lower(), name))


def _make_numbered_dir(root: Path, prefix: str, mode: int = 0o700) -> Path:
    entries = _index_for(root)
    lower_prefix = prefix.lower()
    prefix_len = len(prefix)
    index = bisect.bisect_left(entries, (lower_prefix, ""))
    max_existing = -1
    while index < len(entries) and entries[index][0].startswith(lower_prefix):
        number = parse_num(entries[index][1][prefix_len:])
        if number > max_existing:
            max_existing = number
        index += 1

    for _ in range(10):
        new_number = max_existing + 1
        new_name = f"{prefix}{new_number}"
        new_path = root.joinpath(new_name)
        try:
            new_path.mkdir(mode=mode)
        except Exception:
            max_existing = new_number
            continue
        _force_symlink(root, prefix + "current", new_path)
        bisect.insort(entries, (new_name.lower(), new_name))
        return new_path
    raise OSError(f"could not create numbered dir with prefix {prefix} in {root} after 10 tries")


def _mktemp(self: TempPathFactory, basename: str, numbered: bool = True) -> Path:
    if not numbered:
        path = _original_mktemp(self, basename, numbered=False)
        _record(self.getbasetemp(), path.name)
        return path
    basename = self._ensure_relative_to_basetemp(basename)
    path = _make_numbered_dir(self.getbasetemp(), basename)
    self._trace("mktemp", path)
    return path


def install() -> None:
    """Route pytest's temp directory factory through the cached index once."""
    global _installed
    if _installed:
        return
    TempPathFactory.mktemp = _mktemp  # pyright: ignore[reportAttributeAccessIssue]
    _installed = True


def uninstall() -> None:
    """Restore pytest's implementation and drop the index (used by guard tests)."""
    global _installed
    if not _installed:
        return
    TempPathFactory.mktemp = _original_mktemp  # pyright: ignore[reportAttributeAccessIssue]
    _installed = False
    _indexes.clear()


def is_installed() -> bool:
    return _installed
