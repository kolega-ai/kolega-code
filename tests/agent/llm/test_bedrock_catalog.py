"""AWS-doc parsing, catalog conversion, bundled invariants and overlay tests for Amazon Bedrock."""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx
import pytest

from kolega_code.llm.specs import bedrock_catalog as catalog
from kolega_code.llm.specs.catalog import bedrock as bundled
from kolega_code.llm.specs.types import ThinkingEffortSpec
from kolega_code.llm.specs.validation import validate_model_spec
from scripts import refresh_bedrock_catalog as refresh

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "bedrock"
STOP_HEADING = "## **Models supporting StartAsyncInvoke**"
MODE = "bedrock_converse_effort"
CONVERSE = catalog.CONVERSE_EFFORTS

SONNET_5 = "model-card-anthropic-claude-sonnet-5.md"
OPUS_4_5 = "model-card-anthropic-claude-opus-4-5.md"
GPT_56_SOL = "model-card-openai-gpt-56-sol.md"
NOVA_2_LITE = "model-card-amazon-nova-2-lite.md"
GPT_OSS_120B = "model-card-openai-gpt-oss-120b.md"
TITAN = "model-card-amazon-titan-embeddings-g1---text.md"
DEEPSEEK_V3_2 = "model-card-deepseek-deepseek-v3-2.md"
FIXTURE_CARDS = (SONNET_5, OPUS_4_5, GPT_56_SOL, NOVA_2_LITE, GPT_OSS_120B, TITAN, DEEPSEEK_V3_2)


def _fixture(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


def _load_module(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("generated_bedrock_catalog", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _entries(cards: dict[str, str], table: str | None = None) -> dict[str, dict[str, Any]]:
    return dict(catalog.catalog_entries({"table": table or _fixture(catalog.TABLE_FILENAME), "cards": cards}))


def _reasons(cards: dict[str, str], table: str | None = None) -> dict[str, str]:
    rows = catalog.excluded_rows({"table": table or _fixture(catalog.TABLE_FILENAME), "cards": cards})
    return {row["name"]: row["reason"] for row in rows}


def _drop_bullet(markdown: str, label: str) -> str:
    stripped, count = re.subn(rf"^\+\s+\*\*{re.escape(label)}:\*\*.*\n", "", markdown, flags=re.MULTILINE)
    assert count == 1
    return stripped


def _flip_runtime_converse(markdown: str) -> str:
    lines = markdown.splitlines(keepends=True)
    heading = next(
        i for i, line in enumerate(lines) if line.strip() == "**APIs supported on `bedrock-runtime` endpoint**"
    )
    header = next(i for i in range(heading, len(lines)) if lines[i].startswith("| **Messages** |"))
    cells = lines[header + 2].split("|")
    assert "icon-yes.png" in cells[4]
    cells[4] = cells[4].replace("icon-yes.png", "icon-no.png")
    lines[header + 2] = "|".join(cells)
    return "".join(lines)


# --- table -----------------------------------------------------------------


def test_table_parser_yields_fixture_vendor_rows_and_stops_at_trailing_sections() -> None:
    table = _fixture(catalog.TABLE_FILENAME)
    rows = catalog.parse_compatibility_table(table)

    vendors = {row.vendor for row in rows}
    assert {"Anthropic", "Amazon", "OpenAI", "DeepSeek", "xAI", "Z.AI"} <= vendors
    assert not any(vendor.startswith("**") for vendor in vendors)
    assert all(row.card.startswith("model-card-") and row.card.endswith(".md") for row in rows)
    assert all(row.name for row in rows)

    body = table.split(STOP_HEADING)[0]
    assert len(rows) == sum(1 for line in body.splitlines() if line.startswith("| ["))

    # Rows after the trailing StartAsyncInvoke heading are not part of the compatibility table.
    trailing = (
        f"\n{STOP_HEADING}\n\n| Model name | Invoke | Converse | Chat Completions | Responses | Messages |\n"
        "| --- | --- | --- | --- | --- | --- |\n"
        "| [After the stop](model-card-after-the-stop.md) | ![supported](x/icon-yes.png) | "
        "![supported](x/icon-yes.png) | ![not-supported](x/icon-no.png) | ![not-supported](x/icon-no.png) | "
        "![not-supported](x/icon-no.png) |\n"
    )
    assert len(catalog.parse_compatibility_table(table + trailing)) == len(rows)
    unpinned = catalog.parse_compatibility_table((table + trailing).replace(STOP_HEADING, "## Other"))
    assert [row.name for row in unpinned][-1] == "After the stop"

    by_name = {row.name: row for row in rows}
    sonnet = by_name["Claude Sonnet 5"]
    assert (sonnet.vendor, sonnet.card, sonnet.converse_supported) == ("Anthropic", SONNET_5, True)
    # GPT-5.6 Sol is Invoke-no / Converse-yes; Sonnet 5 is Chat-Completions-no / Converse-yes.
    assert by_name["GPT-5.6 Sol"].converse_supported is True
    assert by_name["GPT-5.4"].converse_supported is False
    assert by_name["Titan Embeddings G1 - Text"].converse_supported is False
    assert by_name["Nova 2 Lite"].converse_supported is True
    assert by_name["Command R+"].card == "model-card-cohere-command-r-plus.md"


def test_table_parser_reads_the_converse_column_from_the_header() -> None:
    table = (
        "## Vendor\n\n| Model name | Invoke | Chat Completions | Converse | Responses | Messages |\n"
        "| --- | --- | --- | --- | --- | --- |\n"
        "| [A](model-card-a.md) | ![supported](x/icon-yes.png) | ![supported](x/icon-yes.png) | "
        "![not-supported](x/icon-no.png) | ![supported](x/icon-yes.png) | ![supported](x/icon-yes.png) |\n"
    )
    rows = catalog.parse_compatibility_table(table)
    assert [(row.vendor, row.name, row.card, row.converse_supported) for row in rows] == [
        ("Vendor", "A", "model-card-a.md", False)
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1M tokens", 1_000_000),
        ("128K", 128_000),
        ("1,050,000 tokens", 1_050_000),
        ("524,288 minus input tokens", 524_288),
        ("128K tokens (131,072)", 128_000),
        ("512 tokens", 512),
        ("1.5M tokens", 1_500_000),
        ("Not documented", None),
        ("0K", None),
        ("", None),
    ],
)
def test_token_count_parsing(text: str, expected: int | None) -> None:
    assert catalog.parse_token_count(text) == expected


# --- cards -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("card", "expected"),
    [
        pytest.param(
            SONNET_5,
            dict(
                context_length=1_000_000,
                max_output_tokens=128_000,
                supports_vision=True,
                lifecycle="Active",
                reasoning=(
                    "Supported (adaptive thinking is on by default, including for requests that omit the `thinking` "
                    'field; effort level is configurable, and thinking can be turned off with `"thinking": {"type": '
                    '"disabled"}`) See [Adaptive thinking](claude-messages-adaptive-thinking.html).'
                ),
                converse_on_runtime=True,
                runtime_endpoint=True,
                model_id="anthropic.claude-sonnet-5",
                in_region_supported=False,
                geo_inference_ids=(
                    "us.anthropic.claude-sonnet-5",
                    "eu.anthropic.claude-sonnet-5",
                    "au.anthropic.claude-sonnet-5",
                    "in.anthropic.claude-sonnet-5",
                ),
                global_inference_id="global.anthropic.claude-sonnet-5",
                cache_ttl_1h=True,
            ),
            id="sonnet-5",
        ),
        pytest.param(
            OPUS_4_5,
            dict(
                context_length=200_000,
                max_output_tokens=64_000,
                supports_vision=True,
                lifecycle="Legacy",
                reasoning="Supported",
                converse_on_runtime=True,
                runtime_endpoint=True,
                model_id="anthropic.claude-opus-4-5-20251101-v1:0",
                in_region_supported=False,
                geo_inference_ids=(
                    "us.anthropic.claude-opus-4-5-20251101-v1:0",
                    "eu.anthropic.claude-opus-4-5-20251101-v1:0",
                ),
                global_inference_id="global.anthropic.claude-opus-4-5-20251101-v1:0",
                cache_ttl_1h=True,
            ),
            id="opus-4-5",
        ),
        pytest.param(
            GPT_56_SOL,
            dict(
                context_length=1_050_000,
                max_output_tokens=128_000,
                supports_vision=True,
                lifecycle="Active",
                reasoning=None,
                converse_on_runtime=True,
                runtime_endpoint=True,
                model_id="openai.gpt-5.6-sol",
                in_region_supported=False,
                geo_inference_ids=("us.openai.gpt-5.6-sol",),
                global_inference_id="global.openai.gpt-5.6-sol",
                cache_ttl_1h=False,
            ),
            id="gpt-5.6-sol",
        ),
        pytest.param(
            NOVA_2_LITE,
            dict(
                context_length=1_000_000,
                max_output_tokens=64_000,
                supports_vision=True,
                lifecycle="Active",
                reasoning=(
                    "Supported, off by default (enable with `reasoningConfig`; effort configurable: low, medium, high)"
                ),
                converse_on_runtime=None,
                runtime_endpoint=True,
                model_id="amazon.nova-2-lite-v1:0",
                in_region_supported=True,
                geo_inference_ids=(
                    "us.amazon.nova-2-lite-v1:0",
                    "eu.amazon.nova-2-lite-v1:0",
                    "jp.amazon.nova-2-lite-v1:0",
                ),
                global_inference_id="global.amazon.nova-2-lite-v1:0",
                cache_ttl_1h=False,
            ),
            id="nova-2-lite",
        ),
        pytest.param(
            GPT_OSS_120B,
            dict(
                context_length=128_000,
                max_output_tokens=16_000,
                supports_vision=False,
                lifecycle="Active",
                reasoning="Supported, on by default (effort configurable: low, medium, high)",
                converse_on_runtime=True,
                runtime_endpoint=True,
                model_id="openai.gpt-oss-120b-1:0",
                in_region_supported=True,
                geo_inference_ids=("us-gov.openai.gpt-oss-120b-1:0",),
                global_inference_id=None,
                cache_ttl_1h=False,
            ),
            id="gpt-oss-120b",
        ),
        pytest.param(
            TITAN,
            dict(
                context_length=8_000,
                max_output_tokens=None,
                supports_vision=False,
                lifecycle="Active",
                reasoning=None,
                converse_on_runtime=None,
                runtime_endpoint=True,
                model_id="amazon.titan-embed-text-v1",
                in_region_supported=True,
                geo_inference_ids=(),
                global_inference_id=None,
                cache_ttl_1h=False,
            ),
            id="titan-embeddings",
        ),
        pytest.param(
            DEEPSEEK_V3_2,
            dict(
                context_length=164_000,
                max_output_tokens=8_000,
                supports_vision=False,
                lifecycle="Active",
                reasoning=None,
                converse_on_runtime=None,
                runtime_endpoint=True,
                model_id="deepseek.v3.2",
                in_region_supported=True,
                geo_inference_ids=(),
                global_inference_id=None,
                cache_ttl_1h=False,
            ),
            id="deepseek-v3.2",
        ),
    ],
)
def test_card_parser_pins_documented_facts(card: str, expected: dict[str, Any]) -> None:
    parsed = catalog.parse_model_card(_fixture(card), card=card)
    for field, value in expected.items():
        assert getattr(parsed, field) == value, field
    assert parsed.card == card


def test_card_parser_handles_backtick_free_and_prose_profile_cells() -> None:
    markdown = _fixture(SONNET_5).replace(
        "| bedrock-runtime | anthropic.claude-sonnet-5 | N/A | `us.anthropic.claude-sonnet-5`<br />`eu.anthropic.claude-sonnet-5`"
        "<br />`au.anthropic.claude-sonnet-5`<br />`in.anthropic.claude-sonnet-5` | global.anthropic.claude-sonnet-5 |",
        "| bedrock-runtime | anthropic.claude-sonnet-5 | https://bedrock-runtime.{region}.amazonaws.com "
        "| us.anthropic.claude-sonnet-5 in the US Regions, eu.anthropic.claude-sonnet-5 in the EU Regions "
        "| global.anthropic.claude-sonnet-5. |",
    )
    assert "https://bedrock-runtime.{region}.amazonaws.com | us.anthropic" in markdown
    parsed = catalog.parse_model_card(markdown)
    assert parsed.in_region_supported is True
    assert parsed.geo_inference_ids == ("us.anthropic.claude-sonnet-5", "eu.anthropic.claude-sonnet-5")
    assert parsed.global_inference_id == "global.anthropic.claude-sonnet-5"


def test_card_parser_reads_a_headerless_programmatic_access_table_and_the_ttl_column_by_header() -> None:
    # The Amazon Ergo card publishes no "In-Region endpoint URL" column at all.
    markdown = _fixture(SONNET_5).replace(
        "| **Endpoint** | **Model ID** | **In-Region endpoint URL** |", "| **Endpoint** | **Model ID** |"
    )
    markdown = markdown.replace(
        "| bedrock-runtime | anthropic.claude-sonnet-5 | N/A |", "| bedrock-runtime | anthropic.claude-sonnet-5 |"
    )
    parsed = catalog.parse_model_card(markdown)
    assert (parsed.model_id, parsed.in_region_supported, parsed.global_inference_id) == (
        "anthropic.claude-sonnet-5",
        False,
        "global.anthropic.claude-sonnet-5",
    )
    assert len(parsed.geo_inference_ids) == 4

    shorter = _fixture(NOVA_2_LITE).replace(
        "| **Explicit Prompt Caching supported** | **Min tokens per cache checkpoint** | "
        "**Max cache checkpoints per request** | **Supported TTL** |",
        "| **Explicit Prompt Caching supported** | **Min tokens per cache checkpoint** | **Cache retention (TTL)** |",
    )
    shorter = re.sub(
        r"^\| Yes \| 1K\\\* \| 4 \| 5 minutes \|.*$",
        "| Yes | 1K\\* | At least 30 minutes |",
        shorter,
        flags=re.MULTILINE,
    )
    assert "| Yes | 1K\\* | At least 30 minutes |" in shorter
    assert catalog.parse_model_card(shorter).cache_ttl_1h is False
    assert catalog.parse_model_card(shorter.replace("At least 30 minutes", "1 hour")).cache_ttl_1h is True


# --- catalog ---------------------------------------------------------------


def test_catalog_entries_includes_documented_converse_rows_and_excludes_titan() -> None:
    cards = {name: _fixture(name) for name in FIXTURE_CARDS}
    payload = catalog.source_payload(FIXTURES)
    entries = dict(catalog.catalog_entries(payload))
    assert [identifier for identifier, _ in catalog.catalog_entries(payload)] == sorted(entries)
    assert set(entries) == {
        "anthropic.claude-sonnet-5",
        "anthropic.claude-opus-4-5-20251101-v1:0",
        "openai.gpt-5.6-sol",
        "amazon.nova-2-lite-v1:0",
        "openai.gpt-oss-120b-1:0",
        "deepseek.v3.2",
    }
    assert payload["cards"] == cards
    linked = {row.card for row in catalog.parse_compatibility_table(payload["table"])}
    assert set(payload["missing_cards"]) == linked - set(cards)
    assert len(payload["missing_cards"]) == len(linked - set(cards))

    for identifier, spec in entries.items():
        validate_model_spec(spec)
        assert spec["pricing"]["status"] == "unverified"
        assert (spec["pricing"]["provider"], spec["pricing"]["model"]) == ("bedrock", identifier)
        assert spec["pricing"]["sources"] == [
            {"url": "https://aws.amazon.com/bedrock/pricing/", "model_id": identifier, "checked_at": "2026-11-01"}
        ]
        assert spec["input_budget"] == "window_minus_output"
        assert spec["default_temperature"] == 1.0
        assert spec["bedrock_card"] in cards

    sonnet = entries["anthropic.claude-sonnet-5"]
    assert (sonnet["context_length"], sonnet["max_completion_tokens"], sonnet["supports_vision"]) == (
        1_000_000,
        128_000,
        True,
    )
    assert sonnet["bedrock_profiles"] == {
        "global": "global.anthropic.claude-sonnet-5",
        "geo": [
            "us.anthropic.claude-sonnet-5",
            "eu.anthropic.claude-sonnet-5",
            "au.anthropic.claude-sonnet-5",
            "in.anthropic.claude-sonnet-5",
        ],
    }
    assert (sonnet["bedrock_family"], sonnet["bedrock_lifecycle"], sonnet["bedrock_card"]) == (
        "anthropic",
        "Active",
        SONNET_5,
    )
    assert sonnet["cache_ttl_1h"] is True
    assert "preferred_edit_protocol" not in sonnet

    assert entries["openai.gpt-5.6-sol"]["preferred_edit_protocol"] == "codex_apply_patch"
    assert entries["openai.gpt-oss-120b-1:0"]["preferred_edit_protocol"] == "codex_apply_patch"
    assert "preferred_edit_protocol" not in entries["amazon.nova-2-lite-v1:0"]
    assert entries["deepseek.v3.2"]["bedrock_profiles"] == {"global": None, "geo": []}
    assert entries["anthropic.claude-opus-4-5-20251101-v1:0"]["bedrock_lifecycle"] == "Legacy"

    reasons = _reasons(cards)
    assert reasons["Titan Embeddings G1 - Text"] == "converse_not_supported"
    assert reasons["Claude Opus 5"] == "card_unavailable"
    assert set(reasons.values()) == {"converse_not_supported", "card_unavailable"}
    assert "Claude Sonnet 5" not in reasons


def test_missing_or_unusable_facts_exclude_the_row_with_a_reason() -> None:
    sonnet = _fixture(SONNET_5)

    def reason(markdown: str) -> str:
        return _reasons({SONNET_5: markdown})["Claude Sonnet 5"]

    assert reason(_drop_bullet(sonnet, "Max output tokens")) == "max_output_undocumented"
    assert reason(_drop_bullet(sonnet, "Context window")) == "context_window_undocumented"
    assert reason(_drop_bullet(sonnet, "Model lifecycle")) == "lifecycle_undocumented"
    assert reason(sonnet.replace("**Model lifecycle:** Active", "**Model lifecycle:** EOL: 2026-07-07")) == (
        "lifecycle_eol_2026_07_07"
    )
    assert reason(sonnet.replace("**Model lifecycle:** Active", "**Model lifecycle:** Legacy in ap-northeast-2")) == (
        "lifecycle_legacy_in_ap_northeast_2"
    )
    assert reason(_flip_runtime_converse(sonnet)) == "converse_not_supported_on_runtime"
    no_ids = re.sub(
        r"^\| bedrock-runtime \|.*$", "| bedrock-runtime | N/A | N/A | N/A | N/A |", sonnet, flags=re.MULTILINE
    )
    assert reason(no_ids) == "model_id_undocumented"
    with pytest.raises(catalog.BedrockCatalogError, match="no cataloguable"):
        _entries({SONNET_5: no_ids})

    assert catalog.excluded_rows({"table": _fixture(catalog.TABLE_FILENAME), "cards": {}})[0] == {
        "name": "Jamba 1.5 Large",
        "card": "model-card-ai21-labs-jamba-1-5-large.md",
        "reason": "card_unavailable",
    }


def test_a_second_row_with_the_same_model_id_is_excluded_as_a_duplicate() -> None:
    table = _fixture(catalog.TABLE_FILENAME)
    line = next(row for row in table.splitlines() if row.startswith(f"| [Claude Sonnet 5]({SONNET_5})"))
    copy = "model-card-anthropic-claude-sonnet-5-copy.md"
    table = table.replace(
        line, f"{line}\n{line.replace(f'[Claude Sonnet 5]({SONNET_5})', f'[Claude Sonnet 5 again]({copy})')}"
    )
    assert f"]({copy})" in table
    cards = {SONNET_5: _fixture(SONNET_5), copy: _fixture(SONNET_5)}
    assert [identifier for identifier, _ in catalog.catalog_entries({"table": table, "cards": cards})] == [
        "anthropic.claude-sonnet-5"
    ]
    assert _reasons(cards, table)["Claude Sonnet 5 again"] == "duplicate_key"


def _without_endpoint_support_table(markdown: str) -> str:
    lines = markdown.splitlines(keepends=True)
    start = next(i for i, line in enumerate(lines) if line.strip() == "**Endpoint support**")
    end = next(i for i in range(start, len(lines)) if lines[i].startswith("| bedrock-mantle"))
    del lines[start : end + 1]
    return "".join(lines)


def test_marketplace_only_cards_are_excluded_whatever_the_table_says() -> None:
    sonnet = _fixture(SONNET_5)
    assert catalog.parse_model_card(sonnet).runtime_endpoint is True
    assert catalog.parse_model_card(re.sub(r"^\| bedrock-.*$", "", sonnet, flags=re.MULTILINE)).runtime_endpoint is None

    def mantle_only(markdown: str) -> None:
        assert catalog.parse_model_card(markdown).runtime_endpoint is False
        assert _reasons({SONNET_5: markdown})["Claude Sonnet 5"] == "marketplace_mantle_only"
        with pytest.raises(catalog.BedrockCatalogError, match="no cataloguable"):
            _entries({SONNET_5: markdown})

    gemma_shaped = re.sub(
        r"^\| bedrock-runtime \| anthropic\.claude-sonnet-5 \| N/A.*$\n",
        "",
        _without_endpoint_support_table(sonnet),
        flags=re.MULTILINE,
    )
    assert gemma_shaped.count("| bedrock-mantle |") == 1
    mantle_only(gemma_shaped)

    icon = "https://docs.aws.amazon.com/bedrock/latest/userguide/images/icons/"
    declined = sonnet.replace(
        f"| bedrock-runtime | ![supported]({icon}icon-yes.png) |",
        f"| bedrock-runtime | ![not-supported]({icon}icon-no.png) |",
    )
    assert declined != sonnet
    mantle_only(declined)
    mantle_only(_drop_bullet(declined, "Max output tokens"))


def test_shared_window_cards_do_not_reserve_the_whole_window_for_output() -> None:
    sonnet = _fixture(SONNET_5)
    assert _entries({SONNET_5: sonnet})["anthropic.claude-sonnet-5"]["input_budget"] == "window_minus_output"
    equal = sonnet.replace("**Max output tokens:** 128K", "**Max output tokens:** 1M")
    spec = _entries({SONNET_5: equal})["anthropic.claude-sonnet-5"]
    assert (spec["context_length"], spec["max_completion_tokens"], spec["input_budget"]) == (
        1_000_000,
        1_000_000,
        "output_shares_window",
    )
    grok = sonnet.replace(
        "**Context window:** 1M tokens", "**Context window:** 524,288 tokens, shared between input and output"
    )
    grok = grok.replace("**Max output tokens:** 128K", "**Max output tokens:** 524,288 minus input tokens")
    spec = _entries({SONNET_5: grok})["anthropic.claude-sonnet-5"]
    assert (spec["context_length"], spec["max_completion_tokens"], spec["input_budget"]) == (
        524_288,
        524_288,
        "output_shares_window",
    )


def test_thinking_specs_follow_the_documented_knobs() -> None:
    specs = _entries({name: _fixture(name) for name in FIXTURE_CARDS})
    assert specs["anthropic.claude-sonnet-5"]["thinking_effort"] == ThinkingEffortSpec(
        options=catalog.CONVERSE_EFFORTS, default="medium", mode=MODE
    )
    assert specs["openai.gpt-5.6-sol"]["thinking_effort"] == ThinkingEffortSpec(
        options=catalog.CONVERSE_EFFORTS, default="medium", mode=MODE
    )
    assert specs["amazon.nova-2-lite-v1:0"]["thinking_effort"] == ThinkingEffortSpec(
        options=("low", "medium", "high"), default="medium", mode=MODE
    )
    assert specs["openai.gpt-oss-120b-1:0"]["thinking_effort"] == ThinkingEffortSpec(
        options=("low", "medium", "high"), default="medium", mode=MODE
    )
    assert "thinking_effort" not in specs["anthropic.claude-opus-4-5-20251101-v1:0"]
    assert "thinking_effort" not in specs["deepseek.v3.2"]


@pytest.mark.parametrize(
    ("key", "family", "reasoning", "expected"),
    [
        ("anthropic.claude-opus-5", "anthropic", "Supported", None),
        ("zai.glm-5.3", "zai", "Supported", None),
        (
            "anthropic.claude-opus-5",
            "anthropic",
            'Supported (off by default; adaptive thinking with `thinking.type: "adaptive"` is recommended)',
            CONVERSE,
        ),
        (
            "nvidia.nemotron-nano-3-30b",
            "nvidia",
            "Supported (effort configurable: none, low, medium, high)",
            ("low", "medium", "high"),
        ),
        (
            "xai.grok-4.7",
            "xai",
            "Supported (configurable: low, medium, high, xhigh)",
            ("low", "medium", "high", "xhigh"),
        ),
        ("zai.glm-5.3", "zai", "Supported (effort configurable: low, medium, high, xhigh, max; default max)", CONVERSE),
        ("openai.gpt-6.1-sol", "openai", None, CONVERSE),
        ("openai.gpt-5.6-terra", "openai", None, CONVERSE),
        ("openai.gpt-oss-20b-1:0", "openai", None, None),
        (
            "openai.gpt-oss-20b-1:0",
            "openai",
            "Supported, on by default (effort configurable: low, medium, high)",
            ("low", "medium", "high"),
        ),
        ("xai.grok-4.6", "xai", "Supported (effort level is configurable)", None),
        ("vendor.model", "vendor", "Supported (budget configurable: 1024)", None),
        ("amazon.nova-2-lite-v1:0", "amazon", None, None),
    ],
)
def test_thinking_rule_matrix(key: str, family: str, reasoning: str | None, expected: tuple[str, ...] | None) -> None:
    spec = catalog._thinking_spec(key, family, reasoning)
    if expected is None:
        assert spec is None
        return
    assert spec is not None
    assert (spec.options, spec.default, spec.mode) == (expected, "medium", MODE)


def test_profile_aliases_map_every_documented_profile_id_to_the_key() -> None:
    entries = catalog.catalog_entries(catalog.source_payload(FIXTURES))
    aliases = catalog.profile_aliases(entries)
    documented = 0
    for identifier, spec in entries:
        profiles = spec["bedrock_profiles"]
        documented += len(profiles["geo"]) + bool(profiles["global"])
        for profile_id in (*profiles["geo"], profiles["global"]):
            if profile_id:
                assert aliases[profile_id] == identifier
    assert len(aliases) == documented
    assert aliases["us.anthropic.claude-sonnet-5"] == "anthropic.claude-sonnet-5"
    assert aliases["global.anthropic.claude-opus-4-5-20251101-v1:0"] == "anthropic.claude-opus-4-5-20251101-v1:0"
    assert aliases["us-gov.openai.gpt-oss-120b-1:0"] == "openai.gpt-oss-120b-1:0"
    assert "anthropic.claude-sonnet-5" not in aliases


def test_a_card_without_a_foundation_model_id_keys_on_a_profile_id() -> None:
    haiku = _fixture(SONNET_5).replace("| bedrock-runtime | anthropic.claude-sonnet-5 |", "| bedrock-runtime | N/A |")
    spec = _entries({SONNET_5: haiku})["global.anthropic.claude-sonnet-5"]
    assert spec["bedrock_family"] == "anthropic"
    assert spec["bedrock_profiles"]["global"] == "global.anthropic.claude-sonnet-5"
    assert catalog.profile_aliases([("global.anthropic.claude-sonnet-5", spec)])["us.anthropic.claude-sonnet-5"] == (
        "global.anthropic.claude-sonnet-5"
    )

    geo_only = _fixture(GPT_OSS_120B).replace(
        "| bedrock-runtime | openai.gpt-oss-120b-1:0 |", "| bedrock-runtime | Not supported |"
    )
    spec = _entries({GPT_OSS_120B: geo_only})["us-gov.openai.gpt-oss-120b-1:0"]
    assert spec["bedrock_family"] == "openai"
    assert spec["preferred_edit_protocol"] == "codex_apply_patch"
    # The bullet's documented ladder still applies to a geo-keyed entry.
    assert spec["thinking_effort"] == ThinkingEffortSpec(options=("low", "medium", "high"), default="medium", mode=MODE)


def test_featured_ids_skip_uncatalogued_models_and_always_include_the_default() -> None:
    entries = [("zzz", {}), (catalog.DEFAULT_MODEL, {}), ("aaa", {})]
    assert catalog.featured_ids(entries) == [catalog.DEFAULT_MODEL]
    assert catalog.featured_ids(entries, always_include=["zzz", "missing"]) == [catalog.DEFAULT_MODEL, "zzz"]
    assert catalog.featured_ids(
        entries, always_include=[catalog.DEFAULT_MODEL], featured_order=["zzz", "aaa", "nope"]
    ) == [
        "zzz",
        "aaa",
        catalog.DEFAULT_MODEL,
    ]
    fixture_entries = catalog.catalog_entries(catalog.source_payload(FIXTURES))
    assert catalog.featured_ids(fixture_entries, always_include=[catalog.DEFAULT_MODEL]) == [
        "anthropic.claude-sonnet-5",
        "openai.gpt-5.6-sol",
        "amazon.nova-2-lite-v1:0",
        "openai.gpt-oss-120b-1:0",
        "deepseek.v3.2",
    ]


def test_render_orders_featured_first_and_marks_them() -> None:
    base = {"context_length": 100, "max_completion_tokens": 10, "input_budget": "window_minus_output"}
    entries = [
        ("zzz", dict(base)),
        (
            "anthropic.claude-sonnet-5",
            {
                **base,
                "bedrock_profiles": {"global": None, "geo": ["us.anthropic.claude-sonnet-5"]},
                "thinking_effort": ThinkingEffortSpec(options=("low",), default="low", mode=MODE),
            },
        ),
        ("aaa", dict(base)),
        (catalog.DEFAULT_MODEL, dict(base)),
    ]
    source = catalog.render_catalog_module(entries, header_lines=["Generated", "", "Regenerate"])
    assert source.startswith("# Generated\n#\n# Regenerate\n\nfrom typing import Any, Dict, Tuple\n\n")
    namespace: dict[str, Any] = {}
    exec(compile(source, "<generated>", "exec"), namespace)  # noqa: S102 - generated source under test
    specs = namespace["BEDROCK_SPECS"]
    assert list(specs) == [
        ("bedrock", catalog.DEFAULT_MODEL),
        ("bedrock", "anthropic.claude-sonnet-5"),
        ("bedrock", "aaa"),
        ("bedrock", "zzz"),
    ]
    assert [specs[key].get("featured", False) for key in specs] == [True, True, False, False]
    assert specs[("bedrock", "anthropic.claude-sonnet-5")]["thinking_effort"] == ThinkingEffortSpec(
        options=("low",), default="low", mode=MODE
    )
    assert specs[("bedrock", "anthropic.claude-sonnet-5")]["bedrock_profiles"]["geo"] == [
        "us.anthropic.claude-sonnet-5"
    ]


def test_payload_shape_errors_are_reported() -> None:
    with pytest.raises(catalog.BedrockCatalogError, match="no 'table'"):
        catalog.catalog_entries({"cards": {}})
    with pytest.raises(catalog.BedrockCatalogError, match="no 'table'"):
        catalog.excluded_rows({"table": 7})
    with pytest.raises(catalog.BedrockCatalogError, match="no model rows"):
        catalog.excluded_rows({"table": "## Vendor\n\nnothing"})
    with pytest.raises(catalog.BedrockCatalogError, match="no cataloguable"):
        catalog.catalog_entries({"table": _fixture(catalog.TABLE_FILENAME), "cards": {}})


# --- json / cache ----------------------------------------------------------


def test_spec_json_round_trip_keeps_bedrock_facts_and_thinking() -> None:
    spec = _entries({SONNET_5: _fixture(SONNET_5)})["anthropic.claude-sonnet-5"]
    payload = catalog.spec_to_jsonable(spec)
    assert payload["thinking_effort"] == {"options": list(catalog.CONVERSE_EFFORTS), "default": "medium", "mode": MODE}
    json.dumps(payload)
    restored = catalog.spec_from_jsonable(payload)
    assert restored == spec
    assert restored["thinking_effort"] == spec["thinking_effort"]
    for key in (
        "bedrock_profiles",
        "bedrock_family",
        "bedrock_lifecycle",
        "bedrock_card",
        "cache_ttl_1h",
        "bedrock_cache_points",
    ):
        assert restored[key] == spec[key]
    assert restored["bedrock_cache_points"] == ["system", "messages", "tools"]
    assert _entries({NOVA_2_LITE: _fixture(NOVA_2_LITE)})["amazon.nova-2-lite-v1:0"]["bedrock_cache_points"] == [
        "system",
        "messages",
    ]
    assert _entries({GPT_56_SOL: _fixture(GPT_56_SOL)})["openai.gpt-5.6-sol"]["bedrock_cache_points"] == [
        "system",
        "messages",
    ]
    assert _entries({GPT_OSS_120B: _fixture(GPT_OSS_120B)})["openai.gpt-oss-120b-1:0"]["bedrock_cache_points"] == []
    assert _entries({DEEPSEEK_V3_2: _fixture(DEEPSEEK_V3_2)})["deepseek.v3.2"]["bedrock_cache_points"] == []
    assert "thinking_effort" not in catalog.spec_from_jsonable(
        catalog.spec_to_jsonable(_entries({DEEPSEEK_V3_2: _fixture(DEEPSEEK_V3_2)})["deepseek.v3.2"])
    )

    broken = {**payload, "thinking_effort": {**payload["thinking_effort"], "mode": "cloudflare_reasoning_effort"}}
    with pytest.raises(ValueError, match="thinking_effort"):
        catalog.spec_from_jsonable(broken)
    with pytest.raises(ValueError, match="thinking_effort"):
        catalog.spec_from_jsonable({**payload, "thinking_effort": {**payload["thinking_effort"], "default": "ultra"}})
    with pytest.raises(ValueError, match="thinking_effort"):
        catalog.spec_from_jsonable({**payload, "thinking_effort": {**payload["thinking_effort"], "options": []}})
    with pytest.raises(ValueError, match="bedrock_profiles"):
        catalog.spec_from_jsonable({**payload, "bedrock_profiles": "us.anthropic.claude-sonnet-5"})
    with pytest.raises(ValueError, match="input_budget"):
        catalog.spec_from_jsonable({"context_length": 1, "max_completion_tokens": 1})


def test_cache_round_trip_and_corrupt_file_tolerance(tmp_path: Path) -> None:
    entries = catalog.catalog_entries(catalog.source_payload(FIXTURES))
    path = tmp_path / catalog.CACHE_FILENAME
    assert catalog.load_cache(path) == []
    path.write_text("{not json", encoding="utf-8")
    assert catalog.load_cache(path) == []
    path.write_text(json.dumps({"schema_version": 99, "models": []}), encoding="utf-8")
    assert catalog.load_cache(path) == []

    catalog.save_cache(path, entries, fetched_at="2026-12-02")
    assert catalog.load_cache(path) == entries
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    assert (on_disk["schema_version"], on_disk["provider"], on_disk["fetched_at"]) == (
        catalog.CACHE_SCHEMA_VERSION,
        "bedrock",
        "2026-12-02",
    )

    on_disk["models"][0]["spec"]["thinking_effort"]["mode"] = "openai_reasoning_effort"
    on_disk["models"].append({"id": "bedrock/broken", "spec": {"context_length": "many"}})
    on_disk["models"].append({"id": "", "spec": {}})
    path.write_text(json.dumps(on_disk), encoding="utf-8")
    assert catalog.load_cache(path) == entries[1:]


# --- fetch -----------------------------------------------------------------


def test_fetch_downloads_the_table_and_every_linked_card_recording_failures() -> None:
    table = _fixture(catalog.TABLE_FILENAME)
    served = {SONNET_5: _fixture(SONNET_5), DEEPSEEK_V3_2: _fixture(DEEPSEEK_V3_2)}
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url == httpx.URL(catalog.MODELS_URL):
            return httpx.Response(200, text=table)
        name = request.url.path.rsplit("/", 1)[-1]
        return httpx.Response(200, text=served[name]) if name in served else httpx.Response(404, text="not found")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        payload = catalog.fetch_models(client=client)

    linked = list(dict.fromkeys(row.card for row in catalog.parse_compatibility_table(table)))
    assert payload["table"] == table
    assert payload["cards"] == served
    assert payload["missing_cards"] == [card for card in linked if card not in served]
    assert len(seen) == 1 + len(linked)
    assert str(seen[0].url) == catalog.MODELS_URL
    assert all(
        str(request.url) == f"{catalog.CARD_BASE_URL}{name}" for request, name in zip(seen[1:], linked, strict=True)
    )

    def failing(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text=f"unavailable: {request.url.path}")

    with httpx.Client(transport=httpx.MockTransport(failing)) as client:
        with pytest.raises(httpx.HTTPStatusError):
            catalog.fetch_models(client=client)


def test_catalog_module_keeps_httpx_off_the_cli_start_path() -> None:
    code = (
        "import sys, kolega_code.llm.specs.bedrock_catalog as m; "
        "assert 'httpx' not in sys.modules, 'httpx imported at start'; assert callable(m.fetch_models)"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


# --- bundled + script ------------------------------------------------------


def test_bundled_catalog_structural_invariants() -> None:
    source = (REPO_ROOT / "kolega_code" / "llm" / "specs" / "catalog" / "bedrock.py").read_text(encoding="utf-8")
    keys = re.findall(r'^    \("(bedrock)", "([^"]+)"\): \{$', source, flags=re.MULTILINE)
    assert keys
    assert len(keys) == len(set(keys))
    assert list(bundled.BEDROCK_SPECS) == keys
    assert (catalog.PROVIDER, catalog.DEFAULT_MODEL) in bundled.BEDROCK_SPECS
    assert "do not edit by hand" in source
    assert catalog.MODELS_URL in source
    assert "Regenerate with: uv run python scripts/refresh_bedrock_catalog.py" in source

    featured = [model for _, model in keys if bundled.BEDROCK_SPECS[("bedrock", model)].get("featured")]
    assert featured[0] == catalog.DEFAULT_MODEL
    order = {model: index for index, model in enumerate(catalog.FEATURED_MODEL_IDS)}
    assert featured == sorted(featured, key=lambda model: order[model])
    rest = [model for _, model in keys if model not in featured]
    assert rest == sorted(rest)

    for (provider, model), spec in bundled.BEDROCK_SPECS.items():
        assert provider == "bedrock"
        validate_model_spec(spec)
        assert spec["bedrock_card"].startswith("model-card-") and spec["bedrock_card"].endswith(".md")
        assert spec["bedrock_lifecycle"] in ("Active", "Legacy")
        cache_points = spec.get("bedrock_cache_points")
        assert isinstance(cache_points, list)
        assert set(cache_points) <= {"system", "messages", "tools"}
        assert spec["pricing"]["provider"] == "bedrock" and spec["pricing"]["model"] == model
        assert spec["default_temperature"] == 1.0
        if spec["bedrock_family"] == "openai":
            assert spec["preferred_edit_protocol"] == "codex_apply_patch"
        else:
            assert "preferred_edit_protocol" not in spec
        thinking = spec.get("thinking_effort")
        if thinking is not None:
            assert thinking.mode == MODE
            assert thinking.options and set(thinking.options) <= set(catalog.CONVERSE_EFFORTS)
            assert thinking.default in thinking.options
        if spec["input_budget"] == "window_minus_output":
            assert spec["max_completion_tokens"] < spec["context_length"]
        restored = catalog.spec_from_jsonable(catalog.spec_to_jsonable(spec))
        assert restored == spec
    json.dumps([catalog.spec_to_jsonable(spec) for spec in bundled.BEDROCK_SPECS.values()])


def test_refresh_script_main_from_source_dir_writes_an_importable_module(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "nested" / "bedrock.py"
    code = refresh.main(["--source-dir", str(FIXTURES), "--output", str(output), "--skip-format", "--report"])
    assert code == 0
    module = _load_module(output)
    expected = catalog.catalog_entries(catalog.source_payload(FIXTURES))
    assert sorted(module.BEDROCK_SPECS) == [("bedrock", identifier) for identifier, _ in expected]
    assert module.BEDROCK_SPECS[("bedrock", "anthropic.claude-sonnet-5")]["context_length"] == 1_000_000
    assert [identifier for identifier, spec in module.BEDROCK_SPECS.items() if spec.get("featured")] == [
        ("bedrock", "anthropic.claude-sonnet-5"),
        ("bedrock", "openai.gpt-5.6-sol"),
        ("bedrock", "amazon.nova-2-lite-v1:0"),
        ("bedrock", "openai.gpt-oss-120b-1:0"),
        ("bedrock", "deepseek.v3.2"),
    ]
    assert module.BEDROCK_SPECS[("bedrock", "anthropic.claude-opus-4-5-20251101-v1:0")].get("featured", False) is False

    out = capsys.readouterr().out
    assert "6 models, 5 featured" in out
    assert "WARNING: 134 linked model cards" in out
    assert "card_unavailable" in out and "Claude Opus 5" in out
    assert "converse_not_supported" in out and "Titan Embeddings G1 - Text" in out

    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / catalog.TABLE_FILENAME).write_text("# API compatibility\n\n## Vendor\n", encoding="utf-8")
    assert refresh.main(["--source-dir", str(empty), "--output", str(tmp_path / "x.py"), "--skip-format"]) == 1
    assert (
        refresh.main(["--source-dir", str(tmp_path / "missing"), "--output", str(tmp_path / "x.py"), "--skip-format"])
        == 1
    )
    errors = capsys.readouterr().err
    assert "ERROR: The compatibility table yielded no model rows" in errors
    assert "ERROR: could not read the Amazon Bedrock compatibility table" in errors


def test_refresh_script_header_states_the_rules() -> None:
    lines = refresh._header_lines(entry_count=3, featured_count=2, snapshot_date="2026-12-02")
    text = "\n".join(lines)
    assert lines[0] == "Generated by scripts/refresh_bedrock_catalog.py — do not edit by hand."
    assert catalog.MODELS_URL in text and "snapshot 2026-12-02" in text
    assert "Documented facts only" in text
    assert "Serverless only" in text and "Bedrock Marketplace" in text
    assert catalog.GPT_EFFORT_SOURCE in text
    assert "3 Converse models, 2 featured." in text
    assert text.rstrip().endswith("Regenerate with: uv run python scripts/refresh_bedrock_catalog.py")
