"""The Python eval runner emits one frame per completed stdout/stderr line."""

from __future__ import annotations

from typing import Any

import pytest

from kolega_code.agent.eval import runner


@pytest.fixture
def frames(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    emitted: list[dict[str, Any]] = []
    monkeypatch.setattr(runner, "_emit", emitted.append)
    return emitted


def test_one_write_with_several_lines_emits_each_line_in_order(frames: list[dict[str, Any]]) -> None:
    stream = runner._FrameStream("stdout")  # noqa: SLF001

    assert stream.write("one\ntwo\nthree") == len("one\ntwo\nthree")

    assert [frame["data"] for frame in frames] == ["one\n", "two\n"]
    assert all(frame["type"] == "stdout" for frame in frames)
    stream.flush()
    assert [frame["data"] for frame in frames] == ["one\n", "two\n", "three"]


def test_partial_line_spans_writes_without_reordering(frames: list[dict[str, Any]]) -> None:
    stream = runner._FrameStream("stderr")  # noqa: SLF001

    stream.write("one\ntw")
    stream.write("o\n\nthree\n")
    stream.flush()

    assert [frame["data"] for frame in frames] == ["one\n", "two\n", "\n", "three\n"]
    assert all(frame["type"] == "stderr" for frame in frames)


def test_empty_write_emits_nothing(frames: list[dict[str, Any]]) -> None:
    stream = runner._FrameStream("stdout")  # noqa: SLF001

    assert stream.write("") == 0
    stream.flush()

    assert frames == []
