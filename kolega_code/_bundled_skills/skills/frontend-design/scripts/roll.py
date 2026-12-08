#!/usr/bin/env python3
"""Roll the look of a new interface: three hands of design decisions.

Left to choose, models converge on one look per category: in Kolega's first A/B test a warm
off-white ground, a serif display and a rust accent turned up in four of six builds. Rules that
ban a habit only move the model to the nearest substitute, so this script deals the decisions
that set a look instead: a colour strategy, an exact accent hue, the ground, a type class and
structure, the hero, the page's moment, the app shell and the corner radius.

It deals choices, never assets: no palettes or fonts live here. The agent turns the hands into
tokens (SKILL.md carries the OKLCH recipes) and picks real fonts in the dealt class. To stop it
reaching for the same face every time, each hand also deals a candidate number: the agent lists
five families that fit and uses that one.

Usage:
    python3 scripts/roll.py            # a fresh random roll
    python3 scripts/roll.py --seed X   # the same hands every time for seed X

Without --seed, the FRONTEND_DESIGN_ROLL_SEED environment variable is used when set (for tests
and evaluations); otherwise the roll is random. Standard library only; Python 3.8 or newer.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import random
import secrets
import sys
from dataclasses import dataclass, replace

SEED_ENVIRONMENT_VARIABLE = "FRONTEND_DESIGN_ROLL_SEED"

# Colour strategies and the scheme each allows. The OKLCH recipes for each live in SKILL.md.
STRATEGIES: dict[str, str] = {
    "restrained": (
        "neutral ground tinted slightly toward the hue; the accent marks only the main action, the "
        "selection and the one figure that matters"
    ),
    "committed": (
        "a field in a deep shade or soft tint of the hue owns the hero or one or two bands; the "
        "vivid hue only on small things; the rest is white or near-white and ink"
    ),
    "two-tone": (
        "a pale ground tinted with the hue, and the ink itself set in a deep shade of the same hue"
    ),
    "drenched": (
        "a deep shade of the hue is the ground of the whole page, with light ink and a contrasting "
        "accent"
    ),
    "fields": (
        "white ground; sections alternate between a light tint of the hue and a neutral, one accent"
    ),
    "gallery": (
        "no accent colour at all: ink on white or white on near-black, and pictures or the product "
        "carry every colour on the page"
    ),
}
SCHEMES: dict[str, list[str]] = {
    "restrained": ["light", "light", "dark"],
    "committed": ["light"],
    "two-tone": ["light"],
    "drenched": ["dark"],
    "fields": ["light"],
    "gallery": ["light", "dark"],
}

# Display type classes. The agent chooses a real family in the class.
TYPE_CLASSES: dict[str, str] = {
    "grotesk": "a grotesk with some character (not a neutral system-like sans)",
    "neo-grotesk": "a crisp, neutral neo-grotesk made for interfaces",
    "geometric": "a geometric sans built on circles and straight lines",
    "humanist": "a humanist sans with open, calligraphic shapes",
    "condensed": "a condensed or compressed sans for big headlines",
    "wide": "a wide or expanded display sans",
    "slab": "a slab serif",
    "soft-serif": "a soft, heavy, friendly serif",
    "high-contrast-serif": "a high-contrast serif (didone or sharp display serif)",
    "oldstyle-serif": "an oldstyle or Garalde serif",
    "transitional-serif": "a transitional or screen serif made for reading",
    "mono-led": "a monospace for headlines and figures, with a sans for running text",
}
STRUCTURES: dict[str, str] = {
    "one-family": "one family for everything, display set in its heavier weight",
    "display-and-text": "the display face for headlines only, a quieter sans for text and controls",
    "with-mono": "a text face plus a monospace for figures, codes, times and prices",
}

HEROES: dict[str, str] = {
    "scene": (
        "one full-bleed picture (the user's photo or a generated scene from the product's world) "
        "with the headline on its calm side; the product or the working action rises from its "
        "bottom edge"
    ),
    "product-led": (
        "a short headline over the product itself shown huge (80% or more of the content width), "
        "running past the fold so the page invites a scroll"
    ),
    "working-hero": (
        "the category's main action working right in the hero (a booking slot picker, a search, a "
        "quote calculator, an order menu) beside or under a short headline"
    ),
    "statement": (
        "one very large typographic statement (up to about 120px) with one picture or object set "
        "into or beside it"
    ),
    "index": (
        "the headline over a large list of what is offered (services with prices, collections, "
        "programmes) that is itself the first screen"
    ),
    "picture-then-words": (
        "a full-bleed picture with nothing on it, the headline and actions directly below it"
    ),
    "object": (
        "the product or the thing being worked on, whole, as a cut-out (a photo or a generated "
        "image with a transparent background) shown large straight on the plain page ground, never "
        "boxed in a card or tinted panel"
    ),
}

MOMENTS: dict[str, str] = {
    "word-highlight": (
        "one 12 to 40 word statement that turns from half ink to ink word by word as it scrolls "
        "past the middle of the screen, one word in the accent"
    ),
    "picture-develops": (
        "one large picture that develops once as it enters (grey first, then colour, settling from "
        "a slight zoom over about 1.5 s)"
    ),
    "type-moment": (
        "the name, the address or one number set huge (clamp(56px, 9vw, 140px), tight tracking) as "
        "a section of its own"
    ),
    "live-figure": (
        "a small working calculator or estimator whose result is set large and updates as you type"
    ),
    "object-in-ui": (
        "an object with a transparent background overlapping a real piece of the interface, as if "
        "it sat on the screen"
    ),
}

SHELLS: dict[str, str] = {
    "sidebar": "a 240px sidebar with fluid content beside it",
    "top-bar": "a top bar with the navigation, content in a wide column below",
    "rail": "a 64px icon rail plus a 280px context panel for the current section",
}

RADII: dict[str, str] = {
    "sharp": "2 / 4 / 6 / 8px (small control / control / card / dialog)",
    "soft": "6 / 8 / 12 / 16px",
    "round": "8 / 12 / 18 / 24px, pills for small controls",
}

# Violets (OKLCH hue 265-325) read as the generic "AI app" colour even without gradients, so the
# roll never deals them; the user can still ask for purple.
VIOLET_START, VIOLET_WIDTH = 265, 60
HUE_SPACE = 360 - VIOLET_WIDTH

SERIF_CLASSES = {
    "slab",
    "soft-serif",
    "high-contrast-serif",
    "oldstyle-serif",
    "transitional-serif",
}
WARM_HUES = range(
    15, 76
)  # terracotta, rust, ochre: with a serif on a light page, the common AI look


@dataclass(frozen=True)
class Hand:
    """One dealt set of design decisions."""

    strategy: str
    scheme: str
    hue: int
    type_class: str
    structure: str
    candidate: int
    hero: str
    moment: str
    shell: str
    density: str
    radius: str


def _rng(seed: str) -> random.Random:
    digest = hashlib.sha256(f"kolega-design-roll:{seed}".encode()).hexdigest()
    return random.Random(int(digest[:16], 16))


def _hue(position: int) -> int:
    """Map a position in the violet-free hue space onto the OKLCH hue circle."""
    position %= HUE_SPACE
    return position + VIOLET_WIDTH if position >= VIOLET_START else position


def _distinct(rng: random.Random, options: list[str], count: int) -> list[str]:
    shuffled = list(options)
    rng.shuffle(shuffled)
    return [shuffled[i % len(shuffled)] for i in range(count)]


def deal(seed: str, count: int = 3) -> list[Hand]:
    """Deal `count` hands; the same seed always deals the same hands.

    The hands differ in strategy, type class, hero and moment, and their hues sit at least 60
    degrees apart and outside the violets, so falling back to the second or third hand is a real
    alternative rather than a near-copy.
    """
    rng = _rng(seed)
    strategies = _distinct(rng, list(STRATEGIES), count)
    classes = _distinct(rng, list(TYPE_CLASSES), count)
    heroes = _distinct(rng, list(HEROES), count)
    moments = _distinct(rng, list(MOMENTS), count)
    first_hue = rng.randrange(HUE_SPACE)
    hands = []
    for index in range(count):
        strategy = strategies[index]
        hands.append(
            Hand(
                strategy=strategy,
                scheme=rng.choice(SCHEMES[strategy]),
                hue=_hue(first_hue + index * 100 + rng.randrange(-20, 21)),
                type_class=classes[index],
                structure=rng.choice(sorted(STRUCTURES)),
                candidate=rng.randint(2, 5),
                hero=heroes[index],
                moment=moments[index],
                shell=rng.choice(sorted(SHELLS)),
                density=rng.choice(["compact", "comfortable"]),
                radius=rng.choice(sorted(RADII)),
            )
        )
    return _avoid_cream_cluster(hands, rng)


def _clashes(hand: Hand, type_class: str) -> bool:
    return (
        hand.scheme == "light"
        and hand.strategy != "gallery"
        and hand.hue in WARM_HUES
        and type_class in SERIF_CLASSES
    )


def _avoid_cream_cluster(hands: list[Hand], rng: random.Random) -> list[Hand]:
    """Never deal a warm accent with a serif display on a light page.

    The clashing hand trades its type class with another hand when the trade creates no new clash,
    and otherwise takes an unused sans class, so the hands stay distinct.
    """
    hands = list(hands)
    for index, hand in enumerate(hands):
        if not _clashes(hand, hand.type_class):
            continue
        for other_index, other in enumerate(hands):
            if other_index == index:
                continue
            if not _clashes(hand, other.type_class) and not _clashes(other, hand.type_class):
                hands[index] = replace(hand, type_class=other.type_class)
                hands[other_index] = replace(other, type_class=hand.type_class)
                break
        else:
            used = {h.type_class for h in hands}
            spare = [c for c in TYPE_CLASSES if c not in SERIF_CLASSES and c not in used]
            hands[index] = replace(hand, type_class=rng.choice(spare))
    return hands


def render(hands: list[Hand]) -> str:
    """The hands as compact markdown."""
    lines = []
    for number, hand in enumerate(hands, start=1):
        colour = (
            "no accent hue (gallery)"
            if hand.strategy == "gallery"
            else f"accent hue {hand.hue}° (OKLCH)"
        )
        strategy = STRATEGIES[hand.strategy]
        type_class = TYPE_CLASSES[hand.type_class]
        lines.append(
            f"**Hand {number}.** Colour: `{hand.strategy}`, {hand.scheme}, {colour}: {strategy}.\n"
            f"  Type: `{hand.type_class}` display ({type_class}), `{hand.structure}` "
            f"({STRUCTURES[hand.structure]}); use candidate {hand.candidate} of your five.\n"
            f"  Shape: `{hand.radius}` radius ({RADII[hand.radius]}).\n"
            f"  Persuade pages: hero `{hand.hero}` ({HEROES[hand.hero]}); "
            f"moment `{hand.moment}` ({MOMENTS[hand.moment]}).\n"
            f"  Apps: shell `{hand.shell}` ({SHELLS[hand.shell]}), {hand.density} density."
        )
    return "\n\n".join(lines)


def resolve_seed(explicit: str | None) -> str:
    """The seed to deal from: --seed, then the environment variable, then a fresh random one."""
    for candidate in (explicit, os.environ.get(SEED_ENVIRONMENT_VARIABLE)):
        if candidate and candidate.strip():
            return candidate.strip()
    return secrets.token_hex(6)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Roll three hands of design decisions for a new interface."
    )
    parser.add_argument("--seed", help="deal the same hands every time for this seed")
    parser.add_argument("--count", type=int, default=3, help="number of hands to deal (default 3)")
    args = parser.parse_args(argv)
    if not 1 <= args.count <= len(STRATEGIES):
        parser.error(f"--count must be between 1 and {len(STRATEGIES)}")
    seed = resolve_seed(args.seed)
    print(f"Roll `{seed}` (record it in DESIGN.md; `--seed {seed}` deals these hands again).\n")
    print(render(deal(seed, args.count)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
