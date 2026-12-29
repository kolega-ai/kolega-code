"""The cached tmp_path numbering preserves pytest's names, symlink and isolation."""

from __future__ import annotations

from pathlib import Path

from _pytest.tmpdir import TempPathFactory

from tests import _tmp_path_cache


def _factory(root: Path) -> TempPathFactory:
    return TempPathFactory(
        given_basetemp=None,
        retention_count=3,
        retention_policy="all",
        trace=lambda *_args: None,
        basetemp=root,
        _ispytest=True,
    )


def test_tmp_path_cache_is_installed_by_default() -> None:
    assert _tmp_path_cache.is_installed()


def test_numbered_directories_increment_and_update_the_current_symlink(tmp_path: Path) -> None:
    root = tmp_path / "basetemp"
    root.mkdir()
    factory = _factory(root)

    first = factory.mktemp("case", numbered=True)
    second = factory.mktemp("case", numbered=True)

    assert first.name == "case0"
    assert second.name == "case1"
    assert first.is_dir() and second.is_dir()
    assert (root / "casecurrent").resolve() == second.resolve()


def test_existing_numeric_suffixes_set_the_next_number(tmp_path: Path) -> None:
    root = tmp_path / "basetemp"
    root.mkdir()
    (root / "case4").mkdir()
    (root / "Case7").mkdir()
    (root / "case-notes").mkdir()
    factory = _factory(root)

    created = factory.mktemp("case", numbered=True)

    assert created.name == "case8"


def test_unnumbered_directories_are_recorded_for_later_numbering(tmp_path: Path) -> None:
    root = tmp_path / "basetemp"
    root.mkdir()
    factory = _factory(root)

    plain = factory.mktemp("slot", numbered=False)
    numbered = factory.mktemp("slot", numbered=True)
    numeric = factory.mktemp("slot7", numbered=False)

    assert plain.name == "slot"
    assert numbered.name == "slot0"
    assert numeric.name == "slot7"
    assert factory.mktemp("slot", numbered=True).name == "slot8"
