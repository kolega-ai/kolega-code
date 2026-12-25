"""Tests for probable-secret detection and redaction.

Focus: redaction must never corrupt the document it is scrubbing. A bug bundle was
shipped with an unparseable ``session.json`` because a match span absorbed the
backslash of a JSON ``\\"`` escape, leaving a bare quote behind.
"""

import json

import pytest

from kolega_code.security import (
    SECRET_PLACEHOLDER,
    detect_secrets,
    redact_secrets,
    redact_secrets_in_obj,
)
from kolega_code.security.secrets import _PATTERNS, _keyword_prefixed_matches

# Obviously fake, but shaped like the real thing so the patterns fire.
FAKE_TOKEN = "apify_api_9RtQv3LmZx8KpWn2Yc7BdF4HsJ6Tg1Ae0Nu5"
SOURCE_LINE = f'api_url = f"https://api.example.com/v2/runs?token={FAKE_TOKEN}"'


def test_redacting_serialized_json_keeps_it_parseable():
    """The exact shape that corrupted a real bug bundle."""
    encoded = json.dumps({"text": SOURCE_LINE})

    out = redact_secrets(encoded)

    assert json.loads(out)  # would raise before the fix
    assert FAKE_TOKEN not in out
    assert SECRET_PLACEHOLDER in out


def test_detected_span_never_swallows_a_trailing_escape():
    encoded = json.dumps({"text": SOURCE_LINE})

    spans = [encoded[finding.start : finding.end] for finding in detect_secrets(encoded)]

    assert spans == [FAKE_TOKEN]
    assert not any(span.endswith("\\") for span in spans)


def test_redact_in_obj_redacts_nested_strings_and_preserves_shape():
    payload = {
        "text": SOURCE_LINE,
        "nested": {"deep": [SOURCE_LINE, "harmless"]},
        "count": 3,
        "ratio": 1.5,
        "flag": True,
        "missing": None,
    }

    out = redact_secrets_in_obj(payload)

    assert FAKE_TOKEN not in json.dumps(out)
    assert SECRET_PLACEHOLDER in out["text"]
    assert out["nested"]["deep"][1] == "harmless"
    assert out["count"] == 3
    assert out["ratio"] == 1.5
    assert out["flag"] is True
    assert out["missing"] is None


def test_redact_in_obj_output_is_json_serializable_and_parses():
    out = redact_secrets_in_obj({"text": SOURCE_LINE})

    assert json.loads(json.dumps(out))["text"].endswith("token=" + SECRET_PLACEHOLDER + '"')


def test_redact_in_obj_coerces_and_redacts_non_json_leaves():
    """``json.dumps(default=str)`` stringifies after scrubbing, so such leaves escaped redaction."""

    class Failure:
        def __str__(self) -> str:
            return f"request failed: token={FAKE_TOKEN}"

    out = redact_secrets_in_obj({"error": Failure()})

    assert isinstance(out["error"], str)
    assert FAKE_TOKEN not in out["error"]
    assert SECRET_PLACEHOLDER in out["error"]


def test_redact_in_obj_leaves_keys_alone():
    out = redact_secrets_in_obj({"api_key_name": "harmless"})

    assert "api_key_name" in out


def test_redact_in_obj_applies_configured_extra_values():
    out = redact_secrets_in_obj({"note": "value is hunter2hunter2"}, ["hunter2hunter2"])

    assert "hunter2hunter2" not in out["note"]


def test_redact_in_obj_applies_environment_values_to_every_nested_leaf(monkeypatch):
    monkeypatch.setenv("KOLEGA_TEST_API_KEY", "envsecretvalue123")
    payload = {"outer": [{"text": "envsecretvalue123"}, "harmless"], "count": 1}

    out = redact_secrets_in_obj(payload, include_environment=True)

    assert "envsecretvalue123" not in json.dumps(out)
    assert out["outer"][1] == "harmless"
    assert out["count"] == 1


def test_redact_in_obj_ignores_environment_values_by_default(monkeypatch):
    monkeypatch.setenv("KOLEGA_TEST_API_KEY", "envsecretvalue123")

    out = redact_secrets_in_obj({"text": "envsecretvalue123"})

    assert out["text"] == "envsecretvalue123"


def test_quoted_credential_values_are_still_redacted():
    text = 'DEEPSEEK_API_KEY="quotedsecretvalue123"'

    out = redact_secrets(text)

    assert "quotedsecretvalue123" not in out


# Each detector is screened by a literal every match must contain. One sample
# per category keeps that screen from silently dropping a whole shape.
DETECTOR_SAMPLES = [
    # Split so the repository's private-key pre-commit hook does not read the
    # fixture itself as a leaked key.
    ("private-key", "-----BEGIN RSA " + "PRIVATE KEY-----\nMIIEow\n-----END RSA " + "PRIVATE KEY-----"),
    ("anthropic-token", "sk-ant-api03-abcdefgh12345678"),
    ("api-token", "sk-proj-abcdefgh12345678"),
    ("google-api-key", "AIzaSyA1234567890abcdef"),
    ("github-token", "ghp_abcdefghijklmnopqrstuvwxyz"),
    ("aws-access-key", "AKIAABCDEFGHIJKLMNOP"),
    ("bedrock-api-key", "ABSK" + "abcdefghijklmnopqrstuvwxyz0123456789abcdefghijklmnop" + "="),
    ("slack-token", "xoxb-1234567890-abcdefgh"),
    ("npm-token", "npm_abcdefghijklmnopqrstuvwxyz"),
    ("cloudflare-token", "cfut_abcdefghijklmnopqrstuvwxyz0123456789ABCD"),
    ("authorization", "authorization: Bearer abcdefgh123"),
    ("api-key-header", "x-api-key: abcdefgh123"),
    ("credential-assignment", "API_KEY=supersecretvalue"),
    ("credential-url", "postgres://user:hunter2@db.example.com/app"),
]


@pytest.mark.parametrize(("category", "text"), DETECTOR_SAMPLES)
def test_every_detector_category_still_fires(category, text):
    assert category in {finding.category for finding in detect_secrets(text)}


def test_bedrock_bearer_key_is_masked_including_its_padding():
    key = "ABSK" + "abcdefghijklmnopqrstuvwxyz0123456789" * 3 + "="
    assert len(key) == 113

    out = redact_secrets(f"key {key} end")

    assert key not in out and "abcdefghijklmnopqrstuvwxyz0123456789" not in out
    assert out.endswith(" end") and "= end" not in out
    assert [finding.category for finding in detect_secrets(key)] == ["bedrock-api-key"]
    assert detect_secrets("ABSK keys, ABSKshort, and xABSKabcdefghijklmnopqrstuvwxyz0123456789 are not keys") == ()


@pytest.mark.parametrize(
    "text",
    [
        "MY_TOKEN='abc'",
        "xTOKEN: y",
        "foo=bartoken=1",
        "PASSWORD\n=\n hunter2",
        "private_key:\n  xxx",
        "API_KEY_NAME = harmless",
        "TOKEN",
        "TOKEN=",
        "éTOKEN=1",
        "api__key=hunter2hunter2",
        "a_token_b=1 token_c: 2",
    ],
)
def test_keyword_prefixed_scan_matches_the_plain_regex(text):
    """The screened scan must return the same spans as the pattern it replaces."""
    spec = next(spec for spec in _PATTERNS if spec.keyword_prefixed)

    expected = [(match.start(), match.end(), match.group("value")) for match in spec.pattern.finditer(text)]
    actual = [(match.start(), match.end(), match.group("value")) for match in _keyword_prefixed_matches(spec, text)]

    assert actual == expected


@pytest.mark.parametrize(
    "text",
    [
        # `(?i)` folds these to plain ASCII letters, but `str.casefold` does not,
        # so the letter screen must stand aside rather than miss the credential.
        "PR\u0130VATE_KEY=hunter2hunter2",
        "pr\u0131vate_key=hunter2hunter2",
        "ap\u0130_key=hunter2hunter2",
        # Long s folds to "s" under both, which the screen may assume.
        "\u017fecret=hunter2hunter2",
        "TO\u212aEN=hunter2hunter2",
    ],
)
def test_case_folded_keywords_are_still_redacted(text):
    assert "hunter2hunter2" not in redact_secrets(text)
    assert SECRET_PLACEHOLDER in redact_secrets(text)


def test_redacts_many_findings_in_one_payload():
    line = "SERVICE_TOKEN=sk-abcdefghijklmnopqrstuvwxyz0123456789 ok\n"
    text = line * 500

    out = redact_secrets(text)

    assert out == f"SERVICE_TOKEN={SECRET_PLACEHOLDER} ok\n" * 500
    assert "sk-abcdefgh" not in out
