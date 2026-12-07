"""Reuse Textual CSS parsing across the apps one test worker mounts.

Every TUI test builds its own app, and Textual reparses the same 26 KB
application stylesheet plus each widget's ``DEFAULT_CSS`` for every app. A
parse is pure for a given (CSS source, stylesheet variables) pair, and Textual
only reads the resulting ``RuleSet`` objects after parsing, so a worker can
share one parse instead of repeating it per app. The key carries the
stylesheet variables, so a theme switch still reinstalls its own substituted
rules.

Measured on a 2-vCPU sandbox with ``PYTEST_WORKERS=2``: ``tests/cli`` took
1580.5 s -> 1467.1 s of per-test time in the fast suite (-7.2%), and the whole
suite 1089 s -> 1025 s wall (-5.9%), with identical pass/skip counts.
"""

from __future__ import annotations

from collections.abc import Callable

from textual.css.model import RuleSet
from textual.css.stylesheet import Stylesheet
from textual.css.types import CSSLocation

_CacheKey = tuple[str, CSSLocation, bool, int, str, tuple[tuple[str, str], ...]]

_RULE_CACHE: dict[_CacheKey, list[RuleSet]] = {}
_original_parse_rules: Callable[..., list[RuleSet]] | None = None


def _cached_parse_rules(
    self: Stylesheet,
    css: str,
    read_from: CSSLocation,
    is_default_rules: bool = False,
    tie_breaker: int = 0,
    scope: str = "",
) -> list[RuleSet]:
    key: _CacheKey = (
        css,
        read_from,
        is_default_rules,
        tie_breaker,
        scope,
        tuple(sorted(self._variables.items())),
    )
    rules = _RULE_CACHE.get(key)
    if rules is None:
        assert _original_parse_rules is not None
        rules = _original_parse_rules(self, css, read_from, is_default_rules, tie_breaker, scope)
        _RULE_CACHE[key] = rules
    return rules


def install() -> None:
    """Route Textual's rule parser through the worker-wide cache, once."""
    global _original_parse_rules
    if _original_parse_rules is not None:
        return
    _original_parse_rules = Stylesheet._parse_rules
    setattr(Stylesheet, "_parse_rules", _cached_parse_rules)
