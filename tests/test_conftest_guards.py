"""Protective fixtures defined in the root conftest."""

from __future__ import annotations

import webbrowser

import pytest


def test_webbrowser_is_refused_inside_the_suite(no_real_browser: list[str]) -> None:
    with pytest.raises(AssertionError, match="tried to open a real browser"):
        webbrowser.open("https://example.invalid/")

    with pytest.raises(AssertionError, match="tried to open a real browser"):
        webbrowser.open_new_tab("https://example.invalid/tab")

    assert no_real_browser == ["https://example.invalid/", "https://example.invalid/tab"]
    no_real_browser.clear()
