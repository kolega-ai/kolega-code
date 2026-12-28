"""Tests for private local-state directory and file helpers."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from kolega_code.local_state import PRIVATE_DIR_MODE, ensure_private_dir


def test_ensure_private_dir_repairs_existing_directory_mode(tmp_path: Path) -> None:
    target = tmp_path / "state" / "nested"
    ensure_private_dir(target)
    if os.name != "nt":
        assert stat.S_IMODE(target.stat().st_mode) == PRIVATE_DIR_MODE
        os.chmod(target, 0o755)
        ensure_private_dir(target)
        assert stat.S_IMODE(target.stat().st_mode) == PRIVATE_DIR_MODE


def test_ensure_private_dir_skips_chmod_when_already_private(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if os.name == "nt":
        pytest.skip("POSIX directory modes are not enforced on Windows")
    target = tmp_path / "state"
    ensure_private_dir(target)
    calls: list[tuple[Path, int]] = []
    real_chmod = os.chmod

    def chmod(path: Path, mode: int, *args: object, **kwargs: object) -> None:
        calls.append((Path(path), mode))
        real_chmod(path, mode, *args, **kwargs)

    monkeypatch.setattr(os, "chmod", chmod)
    ensure_private_dir(target)
    assert calls == []


def test_ensure_private_dir_rejects_existing_file(tmp_path: Path) -> None:
    target = tmp_path / "state"
    target.write_text("not a directory", encoding="utf-8")
    with pytest.raises(FileExistsError):
        ensure_private_dir(target)
