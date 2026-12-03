"""Converse error mapping and user-facing copy for Amazon Bedrock (no network)."""

from __future__ import annotations

from typing import Optional

import pytest

from kolega_code.llm.exceptions import (
    LLMAuthenticationError,
    LLMContextWindowExceededError,
    LLMError,
    LLMInternalServerError,
    LLMInvalidRequestError,
    LLMNotFoundError,
    LLMPermissionDeniedError,
    LLMRateLimitError,
    LLMTimeout,
    _provider_error_detail,
    llm_error_message,
    map_bedrock_error,
    map_to_llm_error,
)


def _error(status: Optional[int], body: object = None, error_type: str = "") -> LLMError:
    headers = {"x-amzn-errortype": error_type} if error_type else None
    return map_bedrock_error(status, body, headers)


@pytest.mark.parametrize(
    ("status", "body", "error_type", "expected"),
    [
        (400, {"__type": "ValidationException", "message": "Input is too long"}, "", LLMInvalidRequestError),
        (
            400,
            {"__type": "ValidationException", "message": "input length and `maxTokens` exceed context window"},
            "",
            LLMContextWindowExceededError,
        ),
        (200, {"message": "too long"}, "ModelContextWindowExceededException", LLMContextWindowExceededError),
        (403, {"__type": "AccessDeniedException", "message": "denied"}, "", LLMPermissionDeniedError),
        (404, {"__type": "ResourceNotFoundException", "message": "nope"}, "", LLMNotFoundError),
        (429, {"__type": "ThrottlingException", "message": "slow"}, "", LLMRateLimitError),
        (None, {"message": "warming"}, "ModelNotReadyException", LLMRateLimitError),
        (408, {"__type": "ModelTimeoutException", "message": "late"}, "", LLMTimeout),
        (424, {"__type": "ModelErrorException", "message": "boom"}, "", LLMInternalServerError),
        (503, {"__type": "ServiceUnavailableException", "message": "down"}, "", LLMInternalServerError),
        (500, {"__type": "InternalServerException", "message": "oops"}, "", LLMInternalServerError),
        (401, {"message": "who"}, "UnauthorizedException", LLMAuthenticationError),
        (
            403,
            {"__type": "AccessDeniedException", "message": "Credential should be scoped to a valid region"},
            "",
            LLMAuthenticationError,
        ),
        (
            400,
            {"__type": "ValidationException", "message": "The provided model identifier is invalid."},
            "",
            LLMNotFoundError,
        ),
        (
            400,
            {
                "__type": "ValidationException",
                "message": "data retention mode 'default' is not available for this model",
            },
            "",
            LLMNotFoundError,
        ),
        (
            404,
            {
                "__type": "ResourceNotFoundException",
                "message": "Access denied. This Model is marked by provider as Legacy and you have not been actively using it.",
            },
            "",
            LLMPermissionDeniedError,
        ),
    ],
)
def test_status_and_type_table(status: int, body: object, error_type: str, expected: type[LLMError]) -> None:
    error = _error(status, body, error_type)

    assert type(error) is expected
    assert error.provider == "bedrock"
    assert "BedrockError" in str(error)


def test_region_and_profile_validation_errors_read_as_not_found_with_guidance() -> None:
    error = _error(
        400,
        {
            "__type": "ValidationException",
            "message": "Invocation of model ID anthropic.claude-sonnet-5 with on-demand throughput isn't supported "
            "in region us-east-1",
        },
    )

    assert isinstance(error, LLMNotFoundError)
    assert "inference profile" in llm_error_message(error, model="anthropic.claude-sonnet-5")


def test_permission_denied_copy_names_both_auth_kinds() -> None:
    message = llm_error_message(_error(403, {"message": "denied"}, "AccessDeniedException"), model="m")

    assert "bedrock:InvokeModel" in message and "bedrock:CallWithBearerToken" in message
    assert "Amazon Bedrock console" in message


def test_authentication_copy_lists_every_sign_in_path() -> None:
    error = _error(401, {"message": "bad"}, "UnauthorizedException")

    message = llm_error_message(error, model="m")
    assert "/login bedrock" in message
    assert "AWS_BEARER_TOKEN_BEDROCK" in message and "AWS_ACCESS_KEY_ID" in message
    assert "region it was created in" in message


def test_body_type_wins_over_header_and_header_fallback_works() -> None:
    from_header = map_bedrock_error(400, {"message": "x"}, {"X-Amzn-ErrorType": "ValidationException:http=400"})
    from_body = map_bedrock_error(
        400, {"__type": "ThrottlingException", "message": "x"}, {"x-amzn-errortype": "ValidationException"}
    )

    assert isinstance(from_header, LLMInvalidRequestError)
    assert isinstance(from_body, LLMRateLimitError)


def test_invalid_request_detail_is_surfaced_without_the_prefix() -> None:
    error = _error(400, {"__type": "ValidationException", "message": "The model identifier is invalid"})

    assert _provider_error_detail(error) == "ValidationException: The model identifier is invalid"
    assert "The model identifier is invalid" in llm_error_message(error, model="m")


def test_unmapped_statuses_fall_back_by_class() -> None:
    assert isinstance(_error(418, {"message": "teapot"}, ""), LLMInvalidRequestError)
    assert isinstance(_error(599, {"message": "odd"}, ""), LLMInternalServerError)
    assert type(_error(None, {"message": "odd"}, "")).__name__ == "LLMError"


def test_already_mapped_errors_pass_through_map_to_llm_error() -> None:
    error = _error(429, {"message": "slow"}, "ThrottlingException")

    assert map_to_llm_error(error, "bedrock") is error
