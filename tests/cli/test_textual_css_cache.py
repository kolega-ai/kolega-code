"""The worker-wide Textual rule cache must stay keyed by stylesheet variables."""

from __future__ import annotations

from textual.css.stylesheet import Stylesheet

from ._textual_css_cache import install

install()


def _parsed(css: str, variables: dict[str, str]) -> Stylesheet:
    stylesheet = Stylesheet(variables=variables)
    stylesheet.add_source(css)
    stylesheet.parse()
    return stylesheet


def test_identical_sources_reuse_one_parse() -> None:
    first = _parsed("Label { padding: 1; }", {})
    second = _parsed("Label { padding: 1; }", {})

    assert first.rules[0] is second.rules[0]


def test_variable_substitution_is_not_shared_across_stylesheets() -> None:
    dark = _parsed("Label { color: $accent; }", {"accent": "red"})
    light = _parsed("Label { color: $accent; }", {"accent": "blue"})

    assert dark.rules[0] is not light.rules[0]
    assert "#FF0000" in dark.css
    assert "#0000FF" in light.css
