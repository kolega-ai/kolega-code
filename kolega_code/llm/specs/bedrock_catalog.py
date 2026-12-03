"""Amazon Bedrock catalog conversion: AWS's published API-compatibility table to ``MODEL_SPECS`` entries.

Shared by ``scripts/refresh_bedrock_catalog.py`` (dev-time bundled catalog generator) and the
runtime ``models refresh`` overlay. Every window, output cap, modality and lifecycle value is
copied from the model's own card; a card that documents none excludes the model instead of
borrowing a sibling's number. Only serverless models are catalogued: Converse is served by the
``bedrock-runtime`` endpoint alone, so a card that offers the model on ``bedrock-mantle`` only
(Bedrock Marketplace) is excluded whatever the compatibility table says.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import httpx

from .pricing_feeds import reviewed_pricing, sanitize_spec_pricing
from .types import ThinkingEffortSpec
from .validation import validate_model_spec

PROVIDER = "bedrock"
MODELS_URL = "https://docs.aws.amazon.com/bedrock/latest/userguide/models-api-compatibility.md"
CARD_BASE_URL = "https://docs.aws.amazon.com/bedrock/latest/userguide/"
TABLE_FILENAME = "models-api-compatibility.md"
CACHE_FILENAME = "bedrock_models.json"
CACHE_SCHEMA_VERSION = 1
DEFAULT_MODEL = "anthropic.claude-opus-5"

# Curated picker head, current generation first. The leading entry is DEFAULT_MODEL so
# Settings provider switching lands on the same default; ids the live table no longer
# lists are skipped by ``featured_ids``.
FEATURED_MODEL_IDS: tuple[str, ...] = (
    "anthropic.claude-opus-5",
    "anthropic.claude-sonnet-5",
    "anthropic.claude-fable-5-2",
    "anthropic.claude-opus-5-5",
    "anthropic.claude-sonnet-5-5",
    "anthropic.claude-haiku-5-5",
    "openai.gpt-6.1-sol",
    "openai.gpt-6-sol",
    "openai.gpt-5.6-sol",
    "amazon.ergo-1.0",
    "amazon.nova-2-lite-v1:0",
    "openai.gpt-oss-120b-1:0",
    "openai.gpt-oss-20b-1:0",
    "deepseek.v3.2",
    "qwen.qwen3-coder-next",
    "zai.glm-5.3",
    "zai.glm-5",
    "xai.grok-4.7",
    "minimax.minimax-m2.5",
)

DEFAULT_TEMPERATURE = 1.0
CONVERSE_EFFORTS: tuple[str, ...] = ("low", "medium", "high", "xhigh", "max")
_THINKING_MODE = "bedrock_converse_effort"
# GPT-5.x/6.x cards carry no Reasoning bullet; their ladder is documented in the AWS ML blog
# below (which lists none/low/medium/high/xhigh) and on the GPT-6 Sol card (which adds max).
GPT_EFFORT_SOURCE = (
    "https://aws.amazon.com/blogs/machine-learning/"
    "introducing-explicit-prompt-caching-for-openai-gpt-5-6-models-on-amazon-bedrock"
)
_GPT_EFFORT_ID_PREFIXES = ("openai.gpt-5", "openai.gpt-6")
_CATALOGABLE_LIFECYCLES = ("Active", "Legacy")
_CODEX_APPLY_PATCH_FAMILIES = ("openai",)
# Probed 2026-12-03 against bedrock-runtime us-east-1 (tests/agent/llm/test_bedrock_live.py):
# these reject `inferenceConfig.temperature` with a ValidationException; the cards are silent.
PROBE_SOURCE = "tests/agent/llm/test_bedrock_live.py::test_featured_model_answers_a_tiny_prompt"
_NO_TEMPERATURE_ID_PREFIXES = ("openai.gpt-5", "openai.gpt-6")
_NO_TEMPERATURE_IDS = frozenset({"amazon.ergo-1.0"})
_NO_TEMPERATURE_FAMILIES = ("xai",)
# Same probe: Converse refuses a `system` block for these; the prompt is folded into the first turn.
_NO_SYSTEM_IDS = frozenset({"mistral.mistral-7b-instruct-v0:2", "mistral.mixtral-8x7b-instruct-v0:1"})
# Probed 2026-12-03 against bedrock-runtime us-east-1: only Claude accepts `cachePoint`
# in `tools`; Amazon (Ergo/Nova) and OpenAI GPT-5.6+/6+ accept `system` and `messages`
# only (rejecting `tools` with 400); other families reject `cachePoint` everywhere (403).
_CACHE_POINT_ALL_FIELDS: tuple[str, ...] = ("system", "messages", "tools")
_CACHE_POINT_SYSTEM_AND_MESSAGES: tuple[str, ...] = ("system", "messages")
_CACHE_POINT_SYSTEM_MESSAGES_PREFIXES: tuple[str, ...] = ("openai.gpt-5.6", "openai.gpt-6")


class BedrockCatalogError(RuntimeError):
    """Raised when a Bedrock compatibility payload cannot be used to build a catalog."""


@dataclass(frozen=True)
class CompatRow:
    vendor: str
    name: str
    card: str
    converse_supported: bool


@dataclass(frozen=True)
class ModelCard:
    context_length: int | None
    max_output_tokens: int | None
    supports_vision: bool
    lifecycle: str | None
    reasoning: str | None
    converse_on_runtime: bool | None
    runtime_endpoint: bool | None
    model_id: str | None
    in_region_supported: bool
    geo_inference_ids: tuple[str, ...]
    global_inference_id: str | None
    cache_ttl_1h: bool
    card: str = ""


_TABLE_ROW = re.compile(r"^\| \[([^\]]+)\]\((model-card-[^)|\s]+\.md)\)(?:\\\*)?\s*\|(.*)\|\s*$")
_STOP_HEADING = "## **Models supporting StartAsyncInvoke**"
_BULLET = r"^\+\s+\*\*{}:\*\*\s*(.*)$"
_TOKEN_COUNT = re.compile(r"^\s*(\d[\d,]*(?:\.\d+)?)\s*([KM])?\b", re.IGNORECASE)
_ICON = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_RUNTIME_APIS_HEADING = re.compile(r"^\*\*APIs supported on (?:the )?`bedrock-runtime`(?: endpoint)?\*\*$")
_EFFORT_LIST = re.compile(r"(?:effort(?: level)?\s+)?configurable\s*:\s*([a-z][a-z,\s]*)")
_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9:._-]*")
_MARKDOWN_ESCAPE = re.compile(r"\\([\\`*_{}[\]()#+\-.!|])")
_ABSENT = {"", "n/a", "not supported"}


def parse_compatibility_table(markdown: str) -> list[CompatRow]:
    """Return one row per model in AWS's "API compatibility" table, in document order."""
    rows: list[CompatRow] = []
    vendor = ""
    converse_column = 1
    for line in markdown.splitlines():
        if line.startswith(_STOP_HEADING):
            break
        if line.startswith("## "):
            vendor = line[3:].strip()
            continue
        if line.startswith("| Model name |"):
            labels = _header_labels(line)
            # Data cells exclude the linked model name, so the header index is one too high.
            converse_column = labels.index("converse") - 1 if "converse" in labels else 1
            continue
        match = _TABLE_ROW.match(line)
        if match is None:
            continue
        cells = _cells(match.group(3).strip())
        rows.append(
            CompatRow(
                vendor=vendor,
                name=_MARKDOWN_ESCAPE.sub(r"\1", match.group(1).strip()),
                card=match.group(2),
                converse_supported=converse_column < len(cells) and "icon-yes.png" in cells[converse_column],
            )
        )
    return rows


def parse_token_count(text: str) -> int | None:
    """Parse a card's leading ``1M`` / ``128K`` / ``1,050,000`` token figure."""
    match = _TOKEN_COUNT.match(text)
    if match is None:
        return None
    scale = {"K": 10**3, "M": 10**6}.get((match.group(2) or "").upper(), 1)
    value = Decimal(match.group(1).replace(",", "")) * scale
    if value <= 0 or value != value.to_integral_value():
        return None
    return int(value)


def parse_model_card(markdown: str, *, card: str = "") -> ModelCard:
    """Extract the documented facts one model card publishes."""
    lines = markdown.splitlines()

    def bullet(label: str) -> str | None:
        match = re.search(_BULLET.format(re.escape(label)), markdown, re.MULTILINE)
        return match.group(1).strip() if match else None

    context = bullet("Context window")
    max_output = bullet("Max output tokens")
    access = _programmatic_access(lines)
    in_region = access.get("in-region endpoint url", "")
    return ModelCard(
        context_length=parse_token_count(context) if context else None,
        max_output_tokens=parse_token_count(max_output) if max_output else None,
        supports_vision=_supports_vision(lines),
        lifecycle=bullet("Model lifecycle"),
        reasoning=bullet("Reasoning"),
        converse_on_runtime=_converse_on_runtime(lines),
        runtime_endpoint=_runtime_endpoint(lines),
        model_id=_clean_id(access.get("model id")),
        in_region_supported=in_region.replace("`", "").strip().lower().startswith("http"),
        geo_inference_ids=tuple(_profile_ids(access.get("geo inference id", ""))),
        global_inference_id=next(iter(_profile_ids(access.get("global inference id", ""))), None),
        cache_ttl_1h=_cache_ttl_1h(lines),
        card=card,
    )


def catalog_entries(payload: Any) -> list[tuple[str, dict[str, Any]]]:
    """Return one ``(model id, spec)`` per documented Converse model, sorted by id."""
    entries: dict[str, dict[str, Any]] = {}
    for _, reason, parsed in _assessed(payload):
        if reason or parsed is None:
            continue
        key, family = _catalog_key(parsed)
        entries.setdefault(key, _model_spec(key, family, parsed))
    if not entries:
        raise BedrockCatalogError("The compatibility table yielded no cataloguable Converse models.")
    return sorted(entries.items())


def excluded_rows(payload: Any) -> list[dict[str, str]]:
    """Return every table row that is not catalogued, with its reason code."""
    return [
        {"name": row.name, "card": row.card, "reason": reason}
        for row, reason, _ in _assessed(payload)
        if reason is not None
    ]


def featured_ids(
    entries: Sequence[tuple[str, Mapping[str, Any]]],
    *,
    always_include: Iterable[str] = (),
    featured_order: Sequence[str] = FEATURED_MODEL_IDS,
) -> list[str]:
    """Return the catalogued ids to mark ``featured``, in picker order."""
    known = {identifier for identifier, _ in entries}
    featured: list[str] = []
    seen: set[str] = set()
    for identifier in (*featured_order, *always_include):
        if identifier in known and identifier not in seen:
            featured.append(identifier)
            seen.add(identifier)
    return featured


def profile_aliases(entries: Sequence[tuple[str, Mapping[str, Any]]]) -> dict[str, str]:
    """Map every documented inference-profile id to its catalog key."""
    aliases: dict[str, str] = {}
    for identifier, spec in entries:
        profiles = spec.get("bedrock_profiles")
        if not isinstance(profiles, Mapping):
            continue
        profile_ids = [profiles.get("global"), *(profiles.get("geo") or ())]
        for profile_id in profile_ids:
            if isinstance(profile_id, str) and profile_id and profile_id not in aliases:
                aliases[profile_id] = identifier
    return aliases


def spec_to_jsonable(spec: Mapping[str, Any]) -> dict[str, Any]:
    payload = sanitize_spec_pricing(spec)
    thinking = payload.get("thinking_effort")
    if isinstance(thinking, ThinkingEffortSpec):
        payload["thinking_effort"] = {
            "options": list(thinking.options),
            "default": thinking.default,
            "mode": thinking.mode,
        }
    return payload


def spec_from_jsonable(payload: Mapping[str, Any]) -> dict[str, Any]:
    spec = sanitize_spec_pricing(payload)
    thinking = spec.get("thinking_effort")
    if isinstance(thinking, Mapping):
        options = tuple(str(option) for option in thinking.get("options") or ())
        default = str(thinking.get("default") or "")
        if thinking.get("mode") != _THINKING_MODE or not options or default not in options:
            raise ValueError("invalid thinking_effort in cached spec")
        spec["thinking_effort"] = ThinkingEffortSpec(options=options, default=default, mode=_THINKING_MODE)
    if "bedrock_profiles" in spec and not isinstance(spec["bedrock_profiles"], Mapping):
        raise ValueError("bedrock_profiles must be an object with 'global' and 'geo' keys")
    validate_model_spec(spec)
    return spec


_SPEC_KEY_ORDER: tuple[str, ...] = (
    "context_length",
    "max_completion_tokens",
    "input_budget",
    "default_temperature",
    "supports_vision",
    "preferred_edit_protocol",
    "featured",
    "thinking_effort",
    "pricing",
    "bedrock_profiles",
    "bedrock_family",
    "bedrock_lifecycle",
    "bedrock_card",
    "cache_ttl_1h",
    "bedrock_cache_points",
)


def _render_value(value: Any) -> str:
    if isinstance(value, ThinkingEffortSpec):
        options = ", ".join(repr(option) for option in value.options)
        trailing = "," if len(value.options) == 1 else ""
        return (
            "ThinkingEffortSpec(\n"
            f"            options=({options}{trailing}),\n"
            f"            default={value.default!r},\n"
            f"            mode={value.mode!r},\n"
            "        )"
        )
    return repr(value)


def render_catalog_module(
    entries: Sequence[tuple[str, Mapping[str, Any]]],
    *,
    header_lines: Sequence[str] = (),
) -> str:
    """Render the bundled ``BEDROCK_SPECS`` module: featured first, then alphabetical."""
    featured = featured_ids(entries, always_include=(DEFAULT_MODEL,))
    featured_set = set(featured)
    by_id = dict(entries)
    ordered = [(identifier, by_id[identifier]) for identifier in featured]
    ordered += sorted(((key, spec) for key, spec in entries if key not in featured_set), key=lambda item: item[0])

    lines: list[str] = [f"# {line}".rstrip() for line in header_lines]
    lines += [
        "",
        "from typing import Any, Dict, Tuple",
        "",
        "from kolega_code.llm.specs.types import ThinkingEffortSpec",
        "",
        "BEDROCK_SPECS: Dict[Tuple[str, str], Dict[str, Any]] = {",
    ]
    for identifier, raw_spec in ordered:
        spec = sanitize_spec_pricing(raw_spec)
        if identifier in featured_set:
            spec = {**spec, "featured": True}
        lines.append(f"    ({PROVIDER!r}, {identifier!r}): {{")
        ordered_keys = [key for key in _SPEC_KEY_ORDER if key in spec]
        ordered_keys += sorted(key for key in spec if key not in _SPEC_KEY_ORDER)
        for key in ordered_keys:
            lines.append(f"        {key!r}: {_render_value(spec[key])},")
        lines.append("    },")
    lines.append("}")
    return "\n".join(lines) + "\n"


def build_payload(table: str, cards: Mapping[str, str]) -> dict[str, Any]:
    """Assemble the ``{"table", "cards", "missing_cards"}`` payload the converters consume."""
    missing: list[str] = []
    for row in parse_compatibility_table(table):
        if row.card not in cards and row.card not in missing:
            missing.append(row.card)
    return {"table": table, "cards": dict(cards), "missing_cards": missing}


def fetch_models(*, timeout: float = 30.0, client: httpx.Client | None = None) -> dict[str, Any]:
    """Download the compatibility table and every model card it links."""
    # Refresh-only helper: keep httpx off the CLI start path.
    import httpx

    owned = client is None
    http = client or httpx.Client(timeout=timeout, follow_redirects=True)
    try:
        response = http.get(MODELS_URL)
        response.raise_for_status()
        table = response.text
        cards: dict[str, str] = {}
        missing: list[str] = []
        for row in parse_compatibility_table(table):
            if row.card in cards or row.card in missing:
                continue
            try:
                card = http.get(f"{CARD_BASE_URL}{row.card}")
                card.raise_for_status()
                cards[row.card] = card.text
            except httpx.HTTPError:
                missing.append(row.card)
        return {"table": table, "cards": cards, "missing_cards": missing}
    finally:
        if owned:
            http.close()


def source_payload(directory: Path) -> dict[str, Any]:
    """Read the table and cards from a local directory instead of the network."""
    table = (directory / TABLE_FILENAME).read_text(encoding="utf-8")
    cards: dict[str, str] = {}
    for row in parse_compatibility_table(table):
        path = directory / row.card
        if row.card not in cards and path.is_file():
            cards[row.card] = path.read_text(encoding="utf-8")
    return build_payload(table, cards)


def save_cache(path: Path, entries: Sequence[tuple[str, Mapping[str, Any]]], *, fetched_at: str) -> None:
    """Write a refreshed catalog overlay to ``path`` with private permissions."""
    from kolega_code.local_state import write_private_text

    payload = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "fetched_at": fetched_at,
        "provider": PROVIDER,
        "models": [{"id": identifier, "spec": spec_to_jsonable(spec)} for identifier, spec in entries],
    }
    write_private_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def load_cache(path: Path) -> list[tuple[str, dict[str, Any]]]:
    """Read a catalog overlay, returning ``[]`` for any unusable file."""
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError:
        return []
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return []
    if not isinstance(payload, Mapping) or payload.get("schema_version") != CACHE_SCHEMA_VERSION:
        return []
    models = payload.get("models")
    if not isinstance(models, Sequence) or isinstance(models, (str, bytes)):
        return []

    entries: list[tuple[str, dict[str, Any]]] = []
    for item in models:
        if not isinstance(item, Mapping):
            continue
        identifier = item.get("id")
        spec = item.get("spec")
        if not identifier or not isinstance(spec, Mapping):
            continue
        try:
            entries.append((str(identifier), spec_from_jsonable(spec)))
        except (TypeError, ValueError):
            continue
    return entries


def _cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _header_labels(line: str) -> list[str]:
    return [cell.strip(" *`").lower() for cell in _cells(line)]


def _table_at(lines: Sequence[str], header_index: int) -> list[list[str]]:
    index = header_index + 1
    while index < len(lines) and lines[index].strip().startswith("| ---"):
        index += 1
    rows: list[list[str]] = []
    while index < len(lines) and lines[index].strip().startswith("|"):
        rows.append(_cells(lines[index]))
        index += 1
    return rows


def _header_indexes(lines: Sequence[str], first_label: str) -> Iterator[int]:
    for index, line in enumerate(lines):
        if line.startswith("|") and _header_labels(line)[:1] == [first_label]:
            yield index


def _icon_free_label(cell: str) -> str:
    return _ICON.sub("", cell).strip().lower()


def _supports_vision(lines: Sequence[str]) -> bool:
    for index in _header_indexes(lines, "input modalities"):
        for row in _table_at(lines, index):
            if row and _icon_free_label(row[0]) == "image":
                return "icon-yes.png" in row[0]
    return False


def _converse_on_runtime(lines: Sequence[str]) -> bool | None:
    """``None`` when the card publishes no ``bedrock-runtime`` API table of its own."""
    for index, line in enumerate(lines):
        if not _RUNTIME_APIS_HEADING.match(line.strip()):
            continue
        header_index = index + 1
        while header_index < len(lines) and not lines[header_index].strip():
            header_index += 1
        if header_index >= len(lines) or _header_labels(lines[header_index])[:1] != ["messages"]:
            return None
        labels = _header_labels(lines[header_index])
        rows = _table_at(lines, header_index)
        if "converse" not in labels or not rows:
            return None
        return "icon-yes.png" in rows[0][labels.index("converse")]
    return None


def _runtime_endpoint(lines: Sequence[str]) -> bool | None:
    """``False`` when the card offers the model on ``bedrock-mantle`` only (Bedrock Marketplace)."""
    for index in _header_indexes(lines, "endpoint"):
        rows = [row for row in _table_at(lines, index) if row]
        runtime = next((row for row in rows if row[0] == "bedrock-runtime"), None)
        if runtime is None:
            if any(row[0] == "bedrock-mantle" for row in rows):
                return False
            continue
        if _header_labels(lines[index])[1:2] == ["supported"] and "icon-no.png" in runtime[1]:
            return False
        return True
    return None


def _cache_ttl_1h(lines: Sequence[str]) -> bool:
    for index in _header_indexes(lines, "explicit prompt caching supported"):
        ttl_columns = [position for position, label in enumerate(_header_labels(lines[index])) if "ttl" in label]
        for row in _table_at(lines, index):
            if any(position < len(row) and "1 hour" in row[position].lower() for position in ttl_columns):
                return True
    return False


def _programmatic_access(lines: Sequence[str]) -> dict[str, str]:
    """Return the ``bedrock-runtime`` row of the Programmatic Access table, keyed by header."""
    for index in _header_indexes(lines, "endpoint"):
        labels = _header_labels(lines[index])
        if labels[1:2] != ["model id"]:
            continue
        for row in _table_at(lines, index):
            if row and row[0] == "bedrock-runtime":
                return dict(zip(labels, row))
    return {}


def _clean_id(cell: str | None) -> str | None:
    if cell is None:
        return None
    value = cell.replace("`", "").strip()
    if value.lower() in _ABSENT or re.search(r"\s", value):
        return None
    return value


def _profile_ids(cell: str) -> Iterator[str]:
    # Inference-profile ids are ``<prefix>.<vendor>.<model>``; cells may be ``N/A``,
    # backticked ``<br />`` lists, or prose such as ``us.x.y in the US Regions``.
    for token in _TOKEN.findall(cell.replace("`", "")):
        token = token.rstrip(".:")
        if token.count(".") >= 2:
            yield token


def _slug(value: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (value or "undocumented").lower()).strip("_")


def _catalog_key(card: ModelCard) -> tuple[str, str]:
    """Return ``(catalog key, vendor family)`` from the card's documented ids."""
    candidates: tuple[tuple[str | None, bool], ...] = (
        (card.model_id, False),
        (card.global_inference_id, True),
        (card.geo_inference_ids[0] if card.geo_inference_ids else None, True),
    )
    for key, is_profile in candidates:
        if key:
            body = key.partition(".")[2] if is_profile else key
            return key, body.partition(".")[0]
    return "", ""


def _thinking_spec(key: str, family: str, reasoning: str | None) -> ThinkingEffortSpec | None:
    text = reasoning or ""
    if family == "anthropic" and "adaptive thinking" in text:
        return ThinkingEffortSpec(options=CONVERSE_EFFORTS, default="medium", mode=_THINKING_MODE)
    match = _EFFORT_LIST.search(text)
    if match:
        documented = {value.strip() for value in match.group(1).split(",")}
        options = tuple(effort for effort in CONVERSE_EFFORTS if effort in documented)
        if options:
            return ThinkingEffortSpec(options=options, default="medium", mode=_THINKING_MODE)
    if key.startswith(_GPT_EFFORT_ID_PREFIXES):
        return ThinkingEffortSpec(options=CONVERSE_EFFORTS, default="medium", mode=_THINKING_MODE)
    return None


def _cache_point_fields(key: str, family: str) -> list[str]:
    if family == "anthropic":
        return list(_CACHE_POINT_ALL_FIELDS)
    if family == "amazon" or key.startswith(_CACHE_POINT_SYSTEM_MESSAGES_PREFIXES):
        return list(_CACHE_POINT_SYSTEM_AND_MESSAGES)
    return []


def _model_spec(key: str, family: str, card: ModelCard) -> dict[str, Any]:
    assert card.context_length is not None and card.max_output_tokens is not None
    spec: dict[str, Any] = {
        "context_length": card.context_length,
        "max_completion_tokens": card.max_output_tokens,
        # A card whose output may take the whole window (Grok 4.7) has no input left to reserve.
        "input_budget": "output_shares_window"
        if card.max_output_tokens >= card.context_length
        else "window_minus_output",
        "default_temperature": DEFAULT_TEMPERATURE,
        "supports_vision": card.supports_vision,
    }
    if family in _CODEX_APPLY_PATCH_FAMILIES:
        spec["preferred_edit_protocol"] = "codex_apply_patch"
    if key.startswith(_NO_TEMPERATURE_ID_PREFIXES) or key in _NO_TEMPERATURE_IDS or family in _NO_TEMPERATURE_FAMILIES:
        spec["supports_temperature"] = False
    if key in _NO_SYSTEM_IDS:
        spec["supports_system"] = False
    thinking = _thinking_spec(key, family, card.reasoning)
    if thinking is not None:
        spec["thinking_effort"] = thinking
    spec["pricing"] = reviewed_pricing(PROVIDER, key)
    spec["bedrock_profiles"] = {"global": card.global_inference_id, "geo": list(card.geo_inference_ids)}
    spec["bedrock_family"] = family
    spec["bedrock_lifecycle"] = card.lifecycle
    spec["bedrock_card"] = card.card
    spec["cache_ttl_1h"] = card.cache_ttl_1h
    spec["bedrock_cache_points"] = _cache_point_fields(key, family)
    return spec


def _rows(payload: Any) -> list[CompatRow]:
    table = payload.get("table") if isinstance(payload, Mapping) else None
    if not isinstance(table, str):
        raise BedrockCatalogError("Bedrock payload has no 'table' markdown string.")
    rows = parse_compatibility_table(table)
    if not rows:
        raise BedrockCatalogError("The compatibility table yielded no model rows; its layout may have changed.")
    return rows


def _assessed(payload: Any) -> Iterator[tuple[CompatRow, str | None, ModelCard | None]]:
    rows = _rows(payload)
    raw_cards = payload.get("cards") if isinstance(payload, Mapping) else None
    cards: Mapping[str, str] = raw_cards if isinstance(raw_cards, Mapping) else {}
    seen: set[str] = set()
    for row in rows:
        if not row.converse_supported:
            yield row, "converse_not_supported", None
            continue
        markdown = cards.get(row.card)
        if not isinstance(markdown, str):
            yield row, "card_unavailable", None
            continue
        parsed = parse_model_card(markdown, card=row.card)
        reason = _card_reason(parsed)
        if reason is None:
            key, _ = _catalog_key(parsed)
            if key in seen:
                reason = "duplicate_key"
            seen.add(key)
        yield row, reason, parsed


def _card_reason(card: ModelCard) -> str | None:
    if card.runtime_endpoint is False:
        return "marketplace_mantle_only"
    if card.lifecycle not in _CATALOGABLE_LIFECYCLES:
        return f"lifecycle_{_slug(card.lifecycle)}"
    if card.context_length is None:
        return "context_window_undocumented"
    if card.max_output_tokens is None:
        return "max_output_undocumented"
    if not _catalog_key(card)[0]:
        return "model_id_undocumented"
    if card.converse_on_runtime is False:
        return "converse_not_supported_on_runtime"
    return None
