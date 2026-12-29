"""Cache Textual's computed CSS rules across TUI test apps.

Every ``App.run_test`` builds a new ``App``, and Textual recomputes each node's
``RulesMap`` from the same application stylesheet plus the widget ``DEFAULT_CSS``
on every mount and style refresh. The inputs are identical across tests that
mount the same screen structure, so the computation is repeated thousands of
times in the suite. ``Stylesheet.apply`` is the dominant ``tests/cli`` cost
(30-44% of a module's profile), far above the CSS parse that
``tests/cli/conftest.py`` already caches.

This module wraps ``Stylesheet.apply`` for tests only. A hit replays the
computed rules and the node's style flags through ``replace_rules`` and still
runs ``_process_component_classes``; a miss runs the real ``apply`` and records
its result. The key covers every input ``apply`` reads:

* the stylesheet's source, variables, and invalid-CSS set (hashed once per
  ``Stylesheet``, recomputed when Textual reparses or variables change);
* the node path from the app down, with each node's CSS types, id, classes and
  ``_pseudo_classes_cache_key`` (hover/focus/disabled);
* per-node values for any other pseudo class the stylesheet actually selects
  on (``focus-within``, ``can-focus``, ordered/empty state, ...), evaluated
  individually so two different false/true combinations cannot collide. A
  pseudo class that only appears on a subject compound is evaluated for the
  node alone; only one that can match an ancestor is evaluated along the path;
* the app state behind ``:dark``/``:light``/``:inline``/``:ansi``/``:nocolor``
  and the app's own ``:focus``/``:blur``.

Rules and style flags are shared, not mutated: Textual already reuses one
``RulesMap`` for every node that hits its internal per-pass cache, and
``replace_rules`` only reads it.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

from textual.css import stylesheet as textual_stylesheet
from textual.dom import DOMNode

# Bounded so a worker's retained rule maps stay small next to the TUI suite's
# own heap; larger than one module's working set (the settings screens need
# ~3k distinct keys), so a worker still reuses what the module it is running
# just computed.
MAX_ENTRIES = 6_000

# Widget._pseudo_classes_cache_key already covers these.
_PSEUDO_IN_CACHE_KEY = frozenset({"hover", "focus", "blur", "disabled", "enabled"})
# App state passed separately through the app key.
_APP_PSEUDO_CLASSES = frozenset({"dark", "light", "inline", "ansi", "nocolor"})

_cache: "OrderedDict[Any, tuple[dict[str, Any], tuple[bool, bool, bool, bool]]]" = OrderedDict()
_stats = {"hits": 0, "misses": 0, "skipped": 0}

_original_apply: Any = None
_original_replace_rules: Any = None
_capture_node: DOMNode | None = None
_capture_rules: dict[str, Any] | None = None
_depth = 0


def _stylesheet_signature(stylesheet: Any) -> int:
    rules = stylesheet._rules
    variables = stylesheet._variables
    invalid = stylesheet._invalid_css
    cached = getattr(stylesheet, "_test_style_signature", None)
    if (
        cached is not None
        and cached[0] == id(rules)
        and cached[1] is variables
        and cached[2] == frozenset(invalid)
        and cached[3] == tuple(stylesheet.source)
    ):
        return cached[4]
    signature = hash(
        (
            tuple(
                (read_from, source.content, source.is_defaults, source.tie_breaker, source.scope)
                for read_from, source in stylesheet.source.items()
            ),
            tuple(sorted(variables.items())),
            frozenset(invalid),
        )
    )
    stylesheet._test_style_signature = (
        id(rules),
        variables,
        frozenset(invalid),
        tuple(stylesheet.source),
        signature,
    )
    return signature


def _selecting_pseudo_classes(stylesheet: Any) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Pseudo classes the key must evaluate, split by where they can match.

    A pseudo class on the subject compound (the right-most selector) can only
    change the node's own rules, so it is evaluated once per node. One on an
    earlier compound (an ancestor in a descendant/child selector) can change a
    descendant's rules, so it has to be evaluated on every ancestor. Keeping the
    two apart skips an ancestor-wide ``has_pseudo_class`` call for each pseudo
    class that only ever appears on a subject.
    """
    rules = stylesheet._rules
    cached = getattr(stylesheet, "_test_style_pseudos", None)
    if cached is not None and cached[0] == id(rules):
        return cached[1], cached[2]
    used: set[str] = set()
    ancestor_used: set[str] = set()
    for rule in rules:
        for selector_set in rule.selector_set:
            selectors = selector_set.selectors
            for selector in selectors:
                used.update(selector.pseudo_classes)
            # Selectors are stored left-to-right, so the last one is the subject.
            for selector in selectors[:-1]:
                ancestor_used.update(selector.pseudo_classes)
    excluded = _PSEUDO_IN_CACHE_KEY | _APP_PSEUDO_CLASSES
    node_names = tuple(sorted(used - excluded))
    ancestor_names = tuple(sorted(ancestor_used - excluded))
    stylesheet._test_style_pseudos = (id(rules), node_names, ancestor_names)
    return node_names, ancestor_names


def _app_state(node: DOMNode) -> tuple[Any, ...]:
    try:
        app = node.app
    except Exception:
        return ("no-app",)
    try:
        dark = app.current_theme.dark
    except Exception:
        dark = None
    return (dark, app.app_focus, app.is_inline, app.native_ansi_color, app.no_color)


def _node_key(node: DOMNode, node_pseudos: tuple[str, ...], ancestor_pseudos: tuple[str, ...]) -> tuple[Any, ...]:
    parts: list[tuple[Any, ...]] = []
    names = node_pseudos
    current: Any = node
    while isinstance(current, DOMNode):
        parts.append(
            (
                tuple(sorted(current._css_types)),
                current._id,
                current.classes,
                current._pseudo_classes_cache_key,
                tuple(current.has_pseudo_class(name) for name in names) if names else (),
            )
        )
        names = ancestor_pseudos
        parent = current._parent
        if not isinstance(parent, DOMNode):
            break
        current = parent
    parts.reverse()
    return (tuple(parts), _app_state(node))


def _cache_key(stylesheet: Any, node: DOMNode) -> tuple[Any, ...]:
    node_pseudos, ancestor_pseudos = _selecting_pseudo_classes(stylesheet)
    return (_stylesheet_signature(stylesheet), _node_key(node, node_pseudos, ancestor_pseudos))


def _apply(self, node: DOMNode, *, animate: bool = False, cache: dict | None = None) -> None:
    global _capture_node, _capture_rules, _depth
    if _depth:
        _original_apply(self, node, animate=animate, cache=cache)
        return

    try:
        key = _cache_key(self, node)
    except Exception:
        # A node shape the key does not model must fall back to real Textual
        # behaviour rather than fail the app.
        _stats["skipped"] += 1
        _original_apply(self, node, animate=animate, cache=cache)
        return

    hit = _cache.get(key)
    if hit is not None:
        _stats["hits"] += 1
        _cache.move_to_end(key)
        rules, flags = hit
        (
            node._has_hover_style,
            node._has_focus_within,
            node._has_order_style,
            node._has_odd_or_even,
        ) = flags
        self.replace_rules(node, rules, animate=animate)
        self._process_component_classes(node)
        return

    _stats["misses"] += 1
    _depth += 1
    _capture_node, _capture_rules = node, None
    try:
        _original_apply(self, node, animate=animate, cache=cache)
        captured = _capture_rules
    finally:
        _capture_node, _capture_rules = None, None
        _depth -= 1
    if captured is not None:
        _cache[key] = (
            captured,
            (
                node._has_hover_style,
                node._has_focus_within,
                node._has_order_style,
                node._has_odd_or_even,
            ),
        )
        if len(_cache) > MAX_ENTRIES:
            _cache.popitem(last=False)


def _replace_rules(cls: Any, node: DOMNode, rules: dict[str, Any], animate: bool = False) -> None:
    global _capture_rules
    if _capture_node is node:
        _capture_rules = rules
    _original_replace_rules.__func__(cls, node, rules, animate)


def install() -> None:
    """Wrap Textual's stylesheet apply once per process."""
    global _original_apply, _original_replace_rules
    if _original_apply is not None:
        return
    _original_apply = textual_stylesheet.Stylesheet.apply
    _original_replace_rules = textual_stylesheet.Stylesheet.replace_rules
    textual_stylesheet.Stylesheet.apply = _apply
    textual_stylesheet.Stylesheet.replace_rules = classmethod(  # pyright: ignore[reportAttributeAccessIssue]
        _replace_rules
    )


def uninstall() -> None:
    """Restore Textual's methods and drop the cache (used by the guard tests)."""
    global _original_apply, _original_replace_rules
    if _original_apply is None:
        return
    textual_stylesheet.Stylesheet.apply = _original_apply
    textual_stylesheet.Stylesheet.replace_rules = _original_replace_rules
    _original_apply = None
    _original_replace_rules = None
    clear()


def clear() -> None:
    _cache.clear()
    _stats.update(hits=0, misses=0, skipped=0)


def is_installed() -> bool:
    return _original_apply is not None


def cache_info() -> dict[str, int]:
    return {**_stats, "size": len(_cache)}
