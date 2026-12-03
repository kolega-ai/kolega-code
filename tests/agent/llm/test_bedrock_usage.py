"""Converse usage normalization for Amazon Bedrock (no network).

``usage.inputTokens`` excludes cache reads and writes, so Bedrock belongs to the
Anthropic-shaped family: the inclusive input is reconstructed by adding both back.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import pytest

from kolega_code.config import ModelProvider
from kolega_code.llm.models import Message, RedactedThinkingBlock, TextBlock, ThinkingBlock
from kolega_code.llm.usage import attach_normalized_usage, bedrock_usage_metadata, normalize_usage, usage_token_fields

USAGE = {
    "inputTokens": 10,
    "outputTokens": 7,
    "totalTokens": 21,
    "cacheReadInputTokens": 4,
    "cacheWriteInputTokens": 2,
    "cacheDetails": [{"inputTokens": 2, "ttl": "5m"}],
}


@dataclass
class _Usage:
    inputTokens: int
    outputTokens: int
    cacheReadInputTokens: int


def test_bedrock_is_registered_in_the_anthropic_shaped_family() -> None:
    assert usage_token_fields("bedrock") == ("input_tokens", "output_tokens")
    assert usage_token_fields(ModelProvider.BEDROCK) == ("input_tokens", "output_tokens")


def test_metadata_maps_camel_case_fields_and_keeps_cache_details() -> None:
    metadata = bedrock_usage_metadata(USAGE)

    assert metadata == {
        "input_tokens": 10,
        "output_tokens": 7,
        "cache_read_input_tokens": 4,
        "cache_write_input_tokens": 2,
        "cacheDetails": USAGE["cacheDetails"],
    }


def test_metadata_reads_sdk_style_objects_and_skips_absent_fields() -> None:
    assert bedrock_usage_metadata(_Usage(3, 1, 0)) == {
        "input_tokens": 3,
        "output_tokens": 1,
        "cache_read_input_tokens": 0,
    }
    assert bedrock_usage_metadata(None) == {}


def test_normalize_reconstructs_inclusive_input() -> None:
    usage = normalize_usage(bedrock_usage_metadata(USAGE), "bedrock", "anthropic.claude-sonnet-5")

    assert usage.reported is True
    assert usage.input_tokens == 16
    assert usage.output_tokens == 7
    assert usage.total_tokens == 23
    assert usage.cache_read_input_tokens == 4 and usage.cache_write_input_tokens == 2


def test_normalize_without_cache_fields() -> None:
    usage = normalize_usage(bedrock_usage_metadata({"inputTokens": 5, "outputTokens": 2}), "bedrock", None)

    assert usage.input_tokens == 5 and usage.total_tokens == 7
    assert usage.cache_read_input_tokens is None and usage.cache_write_input_tokens is None


def test_normalize_classifies_missing_and_malformed_usage() -> None:
    missing = normalize_usage({}, "bedrock", "m")
    malformed = normalize_usage({"input_tokens": "ten", "output_tokens": 1}, "bedrock", "m")

    assert missing.reported is False and missing.unavailable_reason == "provider_did_not_report_usage"
    assert malformed.reported is False and malformed.unavailable_reason == "provider_reported_malformed_usage"


def test_message_from_bedrock_attaches_bedrock_usage_and_serializes() -> None:
    response = json.loads(
        json.dumps(
            {
                "output": {"message": {"role": "assistant", "content": [{"text": "hi"}]}},
                "stopReason": "end_turn",
                "usage": USAGE,
            }
        )
    )

    message = Message.from_bedrock(response)
    message = attach_normalized_usage(message, "bedrock", "anthropic.claude-sonnet-5")

    assert message.role == "assistant" and message.get_text_content() == "hi"
    assert message.stop_reason == "end_turn"
    assert message.usage_metadata["provider"] == "bedrock"
    assert message.usage is not None and message.usage.input_tokens == 16
    assert message.content[0].__class__ is TextBlock


def test_message_from_bedrock_handles_signature_only_and_redacted_reasoning() -> None:
    response = {
        "output": {
            "message": {
                "role": "assistant",
                "content": [
                    {"reasoningContent": {"reasoningText": {"text": "", "signature": "sig"}}},
                    {"reasoningContent": {"redactedContent": {"data": "opaque"}}},
                ],
            }
        },
        "stopReason": "end_turn",
    }

    message = Message.from_bedrock(response)

    assert isinstance(message.content, list)
    thinking, redacted = message.content
    assert isinstance(thinking, ThinkingBlock) and thinking.thinking == "" and thinking.signature == "sig"
    assert isinstance(redacted, RedactedThinkingBlock) and redacted.data == "opaque"


@pytest.mark.parametrize("stop_reason", ["malformed_tool_use", "malformed_model_output", "end_turn"])
def test_message_from_bedrock_passes_stop_reasons_through(stop_reason: str) -> None:
    message = Message.from_bedrock(
        {"output": {"message": {"role": "assistant", "content": []}}, "stopReason": stop_reason}
    )

    assert message.stop_reason == stop_reason
