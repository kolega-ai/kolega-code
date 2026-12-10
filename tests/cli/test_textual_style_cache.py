"""Guard the test-only Textual style-rule cache.

The cache is an optimisation, so these tests pin the ways it could change
behaviour: it must actually reuse computed rules across identical apps, its
key must keep apart nodes whose CSS context differs only by ordered pseudo
classes (which the widget's own ``_pseudo_classes_cache_key`` does not cover),
and the same must hold when the ordered state is on an ancestor compound.
"""

from __future__ import annotations

from typing import Any

import pytest
from textual.app import App, ComposeResult
from textual.color import Color
from textual.containers import Vertical
from textual.widgets import Label

from . import _textual_style_cache

RED = str(Color.parse("red"))
BLUE = str(Color.parse("blue"))

pytestmark = pytest.mark.skipif(
    not _textual_style_cache.is_installed(),
    reason="KOLEGA_TEST_STYLE_CACHE=0 disables the cache these tests guard",
)


class _StyledApp(App[None]):
    CSS = """
    Label { color: red; }
    """

    def compose(self) -> ComposeResult:
        yield Label("one", id="one")
        yield Label("two", id="two")


class _FirstChildApp(App[None]):
    CSS = """
    Label { color: red; }
    Vertical > Label:first-child { color: blue; }
    """

    def __init__(self, ids: tuple[str, str]) -> None:
        super().__init__()
        self._ids = ids

    def compose(self) -> ComposeResult:
        with Vertical():
            for node_id in self._ids:
                yield Label(node_id, id=node_id)


class _AncestorLastChildApp(App[None]):
    CSS = """
    Label { color: red; }
    Vertical:last-child > Label { color: blue; }
    """

    def __init__(self, *, decoy: bool) -> None:
        super().__init__()
        self._decoy = decoy

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Label("target", id="target")
        if self._decoy:
            # Mounted after Vertical so both apps register the same widget CSS
            # sources in the same order; only Vertical's sibling position,
            # which `:last-child` on that ancestor compound reads, differs.
            yield Label("decoy", id="decoy")


def _colors(app: App[Any]) -> dict[str, str]:
    return {
        widget.id or type(widget).__name__: str(widget.styles.color)
        for widget in app.screen.walk_children(with_self=True)
    }


async def _mount(app: App[Any]) -> dict[str, str]:
    async with app.run_test() as pilot:
        await pilot.pause()
        return _colors(app)


@pytest.mark.asyncio
async def test_identical_apps_reuse_computed_rules() -> None:
    _textual_style_cache.clear()
    first = await _mount(_StyledApp())
    misses = _textual_style_cache.cache_info()["misses"]
    assert misses > 0
    second = await _mount(_StyledApp())
    info = _textual_style_cache.cache_info()
    assert info["hits"] > 0
    assert first == second


@pytest.mark.asyncio
async def test_ordered_pseudo_class_state_is_part_of_the_key() -> None:
    _textual_style_cache.clear()
    # Both apps have the same nodes, classes and ids; only the sibling order
    # (which `:first-child` reads) differs. A key that dropped that state would
    # replay the first app's blue `#first` rule onto the second app's `#second`.
    first_colors = await _mount(_FirstChildApp(("a", "b")))
    second_colors = await _mount(_FirstChildApp(("b", "a")))

    assert first_colors["a"] == BLUE
    assert first_colors["b"] == RED
    assert second_colors["a"] == RED
    assert second_colors["b"] == BLUE


@pytest.mark.asyncio
async def test_ancestor_pseudo_class_state_is_part_of_the_key() -> None:
    _textual_style_cache.clear()
    # `#target`'s own path is identical in both apps; only Vertical's position
    # among its screen siblings differs. A key that evaluated ordered state for
    # the subject alone (never the ancestors) would replay the decoy app's red
    # rule onto the app where Vertical is the last child.
    with_decoy = await _mount(_AncestorLastChildApp(decoy=True))
    without_decoy = await _mount(_AncestorLastChildApp(decoy=False))

    assert with_decoy["target"] == RED
    assert without_decoy["target"] == BLUE


@pytest.mark.asyncio
async def test_cached_styles_match_uncached_styles() -> None:
    app_with_cache = await _mount(_FirstChildApp(("alpha", "beta")))

    _textual_style_cache.uninstall()
    try:
        app_without_cache = await _mount(_FirstChildApp(("alpha", "beta")))
    finally:
        _textual_style_cache.install()

    assert app_with_cache == app_without_cache
