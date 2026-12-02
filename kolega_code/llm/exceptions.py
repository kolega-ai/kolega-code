"""
This module defines custom exception classes for handling errors related to
Large Language Model (LLM) interactions across different providers. It provides a
base `LLMError` class and specific subclasses for common error scenarios.
Additionally, it includes utility functions to map provider-specific errors
(OpenAI, Google, Anthropic) to these standardized exceptions.

Error Mapping:

| Provider  | Status Code | Mapped LLMError                |
|-----------|-------------|--------------------------------|
| OpenAI    | 400         | `LLMInvalidRequestError`       |
| OpenAI    | 401         | `LLMAuthenticationError`       |
| OpenAI    | 403         | `LLMPermissionDeniedError`     |
| OpenAI    | 404         | `LLMNotFoundError`             |
| OpenAI    | 422         | `LLMUnprocessableEntityError`  |
| OpenAI    | 429         | `LLMRateLimitError`            |
| OpenAI    | 500         | `LLMInternalServerError`       |
| OpenAI    | Other       | `LLMError`                     |
| Google    | 400         | `LLMInvalidRequestError`       |
| Google    | 403         | `LLMPermissionDeniedError`     |
| Google    | 429         | `LLMRateLimitError`            |
| Google    | 500         | `LLMInternalServerError`       |
| Google    | Other       | `LLMError`                     |
| Anthropic | 400         | `LLMInvalidRequestError`       |
| Anthropic | 401         | `LLMAuthenticationError`       |
| Anthropic | 403         | `LLMPermissionDeniedError`     |
| Anthropic | 404         | `LLMNotFoundError`             |
| Anthropic | 402         | `LLMBillingError`              |
| Anthropic | 413         | `LLMContextWindowExceededError`|
| Anthropic | 429         | `LLMRateLimitError`            |
| Anthropic | 500         | `LLMInternalServerError`       |
| Anthropic | 529         | `LLMInternalServerError`       |
| Anthropic | Other       | `LLMError`                     |

"""

import asyncio
import re
import sys
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    # Type hints only. Vendor SDK exception classes are imported lazily inside the
    # mapping functions so a session only loads the SDK for the provider it uses
    # (each provider module imports its own SDK). Error mapping runs on the error
    # path; by then the active provider's SDK is already loaded.
    from anthropic import AnthropicError
    from google.genai.errors import APIError as GoogleAPIError
    from openai import OpenAIError

    from .models import Message

from ..config import ModelProvider


class LLMError(Exception):
    """Base exception class for all LLM-related errors."""

    def __init__(self, message: str, model: str | None = None, provider: str | None = None):
        super().__init__(message)
        self.provider = provider


class LLMBadRequestError(LLMError):
    """Raised when the request to the LLM service is malformed or invalid."""


class LLMUnsupportedParamsError(LLMError):
    """Raised when unsupported parameters are provided to the LLM service."""


class LLMContextWindowExceededError(LLMError):
    """Raised when the input exceeds the model's maximum context window size."""


class LLMContentPolicyViolationError(LLMError):
    """Raised when the request violates the LLM provider's content policy."""


class LLMInvalidRequestError(LLMError):
    """Raised when the request is invalid for reasons other than malformed data."""


class LLMAuthenticationError(LLMError):
    """Raised when authentication with the LLM service fails."""


class LLMPermissionDeniedError(LLMError):
    """Raised when the authenticated user lacks permission for the requested operation."""


class LLMNotFoundError(LLMError):
    """Raised when the requested resource is not found."""


class LLMConnectionError(LLMError):
    """Raised when the transport layer fails — a connection that couldn't be established,
    was dropped/reset, or stalled. Distinct from LLMInternalServerError (a provider 5xx):
    nothing reached the model, or the connection died mid-stream. Transient and retryable."""


class LLMTimeout(LLMConnectionError):
    """Raised when a request to the LLM service times out (a stalled connection). A
    specific kind of LLMConnectionError, e.g. a streaming read exceeding its timeout."""


class LLMIncompleteResponseError(LLMConnectionError):
    """Raised when a streaming response ends without a terminal lifecycle event."""

    def __init__(
        self,
        message: str,
        provider: Optional[str] = None,
        *,
        pending_tool_calls: int = 0,
        partial_output: bool = False,
        partial_message: Optional["Message"] = None,
    ) -> None:
        super().__init__(message=message, provider=provider)
        self.pending_tool_calls = pending_tool_calls
        self.partial_output = partial_output
        self.partial_message = partial_message


class LLMStreamStalled(LLMTimeout):
    """Raised when an open stream delivers nothing within its deadline.

    Carries the facts the retry policy and the UI need: a stall with **no output at
    all** means the endpoint never answered, so retrying it more than once buys
    another full deadline for nothing. ``stage`` is ``first_chunk`` before any event
    arrived and ``stream`` once output had started.
    """

    def __init__(
        self,
        message: str,
        *,
        provider: Optional[str] = None,
        stage: str = "stream",
        timeout_s: float = 0.0,
        bytes_received: int = 0,
        partial_output: bool = False,
    ) -> None:
        super().__init__(message=message, provider=provider)
        self.stage = stage
        self.timeout_s = timeout_s
        self.bytes_received = bytes_received
        self.partial_output = partial_output

    @property
    def zero_output(self) -> bool:
        """True when the stream never produced a single character."""
        return self.bytes_received <= 0


class LLMUnprocessableEntityError(LLMError):
    """Raised when the request is well-formed but cannot be processed."""


class LLMRateLimitError(LLMError):
    """Raised when the rate limit for the LLM service is exceeded."""


class LLMBillingError(LLMError):
    """Raised when the LLM provider rejects a request due to billing or credits."""


class LLMInternalServerError(LLMError):
    """Raised when the LLM service encounters an internal error."""


_BILLING_ERROR_PHRASES = (
    "insufficient balance",
    "insufficient credit",
    "insufficient credits",
    "payment required",
    "billing",
)


def _provider_display_name(provider: str | None) -> str:
    provider_names = {
        ModelProvider.ANTHROPIC.value: "Anthropic",
        ModelProvider.OPENAI.value: "OpenAI",
        ModelProvider.GOOGLE.value: "Google",
        ModelProvider.GROQ.value: "Groq",
        ModelProvider.TOGETHER.value: "Together",
        ModelProvider.FIREWORKS.value: "Fireworks",
        ModelProvider.XAI.value: "xAI",
        ModelProvider.DASHSCOPE.value: "DashScope",
        ModelProvider.MOONSHOT.value: "Moonshot",
        ModelProvider.DEEPSEEK.value: "DeepSeek",
        ModelProvider.LLAMA.value: "Llama",
        ModelProvider.OLLAMA_CLOUD.value: "Ollama Cloud",
        ModelProvider.CLOUDFLARE_WORKERS_AI.value: "Cloudflare Workers AI",
        ModelProvider.OPENROUTER.value: "OpenRouter",
        ModelProvider.VERCEL_AI_GATEWAY.value: "Vercel AI Gateway",
        ModelProvider.PERPLEXITY_AGENT.value: "Perplexity",
        ModelProvider.REFUSELESS.value: "Refuseless",
    }
    if not provider:
        return "The selected provider"
    return provider_names.get(provider, provider.replace("_", " ").replace("-", " ").title())


def billing_error_message(error: LLMBillingError, model: str | None = None) -> str:
    """Return a concise user-facing message for provider billing failures."""
    provider = error.provider
    provider_name = _provider_display_name(provider)
    model_label = f"/{model}" if model else ""
    provider_model = f"{provider_name}{model_label}"

    if provider == ModelProvider.CLOUDFLARE_WORKERS_AI.value:
        return (
            f"{provider_model} could not run this request: the Cloudflare account has used its daily free "
            "Workers AI allocation, or this model requires the Workers Paid plan. Upgrade the account to "
            "Workers Paid or switch to another provider/model in Settings or with /model."
        )

    if provider == ModelProvider.VERCEL_AI_GATEWAY.value:
        return (
            f"{provider_model} could not run this request: the Vercel AI Gateway account has insufficient "
            "credits or this model is restricted on the free tier. Add AI Gateway credits or switch to "
            "a free-tier model or another provider in Settings or with /model."
        )

    return (
        f"{provider_model} could not run this request because {provider_name} reported insufficient balance. "
        f"Add credits to your {provider_name} account or switch to another provider/model in Settings or with /model."
    )


def llm_error_message(error: LLMError, model: str | None = None) -> str:
    """Return concise user-facing copy for terminal LLM failures."""
    if isinstance(error, LLMBillingError):
        return billing_error_message(error, model=model)

    provider_name = _provider_display_name(error.provider)
    model_label = f"/{model}" if model else ""
    provider_model = f"{provider_name}{model_label}"

    if isinstance(error, LLMContextWindowExceededError):
        return (
            "The conversation context became too large for the model. "
            "Oversized tool output is trimmed automatically; please retry the message."
        )

    if isinstance(error, LLMInternalServerError):
        return "There is high traffic on our LLM provider right now. Please try again in a few seconds."

    if isinstance(error, LLMAuthenticationError):
        return f"{provider_model} could not authenticate. Check the API key in Settings or your environment."

    if isinstance(error, LLMPermissionDeniedError):
        return f"{provider_model} rejected this request because the API key does not have access."

    if isinstance(error, LLMNotFoundError):
        return f"{provider_model} was not found. Check the selected provider/model in Settings or with /model."

    if isinstance(error, LLMTimeout):
        return f"{provider_model} timed out while processing this request. Please try again."

    if isinstance(error, LLMConnectionError):
        return f"{provider_model} could not be reached (connection error). Please try again."

    if isinstance(error, LLMContentPolicyViolationError):
        return f"{provider_model} blocked this request due to the provider's content policy."

    if isinstance(
        error,
        (
            LLMBadRequestError,
            LLMUnsupportedParamsError,
            LLMInvalidRequestError,
            LLMUnprocessableEntityError,
        ),
    ):
        detail = _provider_error_detail(error)
        if detail:
            return f"{provider_model} could not process this request: {detail}"
        return f"{provider_model} could not process this request. Check the selected provider/model and try again."

    return f"{provider_model} returned an error: {error}"


_PROVIDER_ERROR_PREFIXES = (
    "OpenAI APIError: ",
    "AnthropicError: ",
    "GoogleAPIError: ",
    "Google APIError: ",
    "Tinker request error: ",
    "Invalid parameter: ",
    "Missing required parameter: ",
    "Invalid parameter type: ",
)
_MAX_PROVIDER_DETAIL_CHARS = 300


def _provider_error_detail(error: LLMError) -> str:
    """Extract a concise, single-line version of the provider's raw error detail.

    Provider bodies are multiline JSON wrapped in a known prefix (e.g.
    ``"OpenAI APIError: Error code: 400 - {...}"``); strip the prefix, collapse
    whitespace, and bound the length so a 400's real cause is visible in the
    turn error instead of only in the diagnostics JSONL.
    """
    detail = str(error)
    for prefix in _PROVIDER_ERROR_PREFIXES:
        if detail.startswith(prefix):
            detail = detail[len(prefix) :]
            break
    detail = " ".join(detail.split())
    if len(detail) > _MAX_PROVIDER_DETAIL_CHARS:
        detail = detail[:_MAX_PROVIDER_DETAIL_CHARS].rstrip() + "…"
    return detail


def _is_billing_status(error: Exception) -> bool:
    return getattr(error, "status_code", None) == 402 or getattr(error, "status", None) == 402


def _is_billing_message(message: str) -> bool:
    message_lower = message.lower()
    return any(phrase in message_lower for phrase in _BILLING_ERROR_PHRASES)


def _anthropic_body_error_message(error: Exception) -> str:
    body = getattr(error, "body", None)
    if not isinstance(body, dict):
        return ""
    error_info = body.get("error")
    if not isinstance(error_info, dict):
        return ""
    return str(error_info.get("message") or "").strip()


# Workers AI envelope codes; the probed bodies live in test_cloudflare_workers_ai_requests.py.
_CLOUDFLARE_BILLING_CODES = frozenset({3036, 5035})
_CLOUDFLARE_BILLING_PHRASES = (
    "daily free allocation",
    "requires a workers paid plan",
    "not available on the workers free plan",
)
_CLOUDFLARE_CONTEXT_CODES = frozenset({5021})
_CLOUDFLARE_CONTEXT_PHRASES = (
    "maximum context length",
    "context window limit",
    "context length",
    "context window",
    "too many input tokens",
    "prompt is too long",
)
_CLOUDFLARE_NOT_FOUND_CODES = frozenset({5007})


_PERPLEXITY_QUOTA_CODES = frozenset(
    {"insufficient_quota", "quota_exceeded", "quota_exhausted", "insufficient_credits", "insufficient_balance"}
)
_PERPLEXITY_QUOTA_MESSAGE = re.compile(
    r"^(?:unauthorized:\s*)?(?:"
    r"you (?:have )?exceeded your (?:api |current )?quota\b|"
    r"(?:your (?:api |current )?)?quota (?:has been )?(?:exceeded|exhausted)\b|"
    r"insufficient (?:credits?|balance)\b|"
    r"your account has run out of credits\b"
    r")",
    re.IGNORECASE,
)


def is_perplexity_quota_error(error: Exception, provider: str | None = None) -> bool:
    """Recognize explicit quota depletion in raw Perplexity OpenAI-SDK errors, including HTTP 401."""
    if provider != ModelProvider.PERPLEXITY_AGENT.value:
        return False
    from openai import OpenAIError

    if not isinstance(error, OpenAIError):
        return False

    codes = [getattr(error, "code", None), getattr(error, "type", None)]
    messages: list[str] = []
    body = getattr(error, "body", None)
    if isinstance(body, dict):
        error_info = body.get("error")
        for entry in (body, error_info):
            if isinstance(entry, dict):
                codes.extend((entry.get("code"), entry.get("type")))
                message = entry.get("message")
                if isinstance(message, str):
                    messages.append(message)
        if isinstance(error_info, str):
            messages.append(error_info)
    elif isinstance(body, str):
        messages.append(body)
    if any(isinstance(code, str) and code in _PERPLEXITY_QUOTA_CODES for code in codes):
        return True
    if not messages:
        message = getattr(error, "message", str(error))
        if isinstance(message, str):
            messages.append(message)
    return any(_PERPLEXITY_QUOTA_MESSAGE.match(" ".join(message.split())) is not None for message in messages)


def _cloudflare_error_codes(error: Exception) -> set[int]:
    """Workers AI's numeric codes from its ``{"errors": [{"code": ...}]}`` envelope."""
    body = getattr(error, "body", None)
    entries = body.get("errors") if isinstance(body, dict) else None
    if not isinstance(entries, list):
        return set()
    codes: set[int] = set()
    for entry in entries:
        code = entry.get("code") if isinstance(entry, dict) else None
        if isinstance(code, int) and not isinstance(code, bool):
            codes.add(code)
        elif isinstance(code, str) and code.isdigit():
            codes.add(int(code))
    return codes


def _map_cloudflare_openai_error(error: "OpenAIError", provider: str) -> Optional[LLMError]:
    status_code = getattr(error, "status_code", None)
    text = str(error).lower()
    codes = _cloudflare_error_codes(error)
    message = f"OpenAI APIError: {str(error)}"
    if codes & _CLOUDFLARE_BILLING_CODES or any(phrase in text for phrase in _CLOUDFLARE_BILLING_PHRASES):
        return LLMBillingError(message=message, provider=provider)
    if (
        codes & _CLOUDFLARE_CONTEXT_CODES
        or status_code == 413
        or (status_code == 400 and any(phrase in text for phrase in _CLOUDFLARE_CONTEXT_PHRASES))
    ):
        return LLMContextWindowExceededError(message=message, provider=provider)
    if codes & _CLOUDFLARE_NOT_FOUND_CODES:
        return LLMNotFoundError(message=message, provider=provider)
    return None


def _is_refuseless_billing_error(error: "OpenAIError") -> bool:
    if _is_billing_status(error):
        return True
    codes = [getattr(error, "code", None), getattr(error, "type", None)]
    body = getattr(error, "body", None)
    if isinstance(body, dict):
        for entry in (body, body.get("error")):
            if isinstance(entry, dict):
                codes.extend((entry.get("code"), entry.get("type")))
    return any(isinstance(code, str) and code == "insufficient_credits" for code in codes)


_VERCEL_BILLING_PHRASES = (
    "free tier users do not have access",
    "add ai gateway credits",
    "restrictedmodelserror",
    "insufficient balance",
    "insufficient credit",
    "insufficient credits",
    "budget",
    "payment required",
)
_VERCEL_CONTEXT_PHRASES = (
    "maximum context length",
    "context window",
    "context length",
    "too many input tokens",
    "prompt is too long",
    "exceeds the context",
)


def _map_vercel_ai_gateway_openai_error(error: "OpenAIError", provider: str) -> Optional[LLMError]:
    status_code = getattr(error, "status_code", None)
    text = str(error).lower()
    body = getattr(error, "body", None)
    param_name = ""
    if isinstance(body, dict):
        for container in (body, body.get("error")):
            if isinstance(container, dict):
                param = container.get("param")
                if isinstance(param, dict) and isinstance(param.get("name"), str):
                    param_name = param["name"].lower()
    message = f"OpenAI APIError: {str(error)}"
    if _is_billing_status(error) or (
        status_code == 403
        and (param_name == "restrictedmodelserror" or any(phrase in text for phrase in _VERCEL_BILLING_PHRASES))
    ):
        return LLMBillingError(message=message, provider=provider)
    if status_code == 413 or (status_code == 400 and any(phrase in text for phrase in _VERCEL_CONTEXT_PHRASES)):
        return LLMContextWindowExceededError(message=message, provider=provider)
    return None


def map_openai_errors(error: "OpenAIError", provider: str | None = None) -> LLMError:
    from openai import (
        APIConnectionError as OpenAIAPIConnectionError,
        APITimeoutError as OpenAIAPITimeoutError,
    )

    # Compatible providers ride the OpenAI SDK; keep their real provider label.
    provider = provider or ModelProvider.OPENAI.value
    if provider == ModelProvider.REFUSELESS.value and _is_refuseless_billing_error(error):
        return LLMBillingError(message=f"OpenAI APIError: {str(error)}", provider=provider)
    if is_perplexity_quota_error(error, provider):
        return LLMBillingError(message=f"OpenAI APIError: {str(error)}", provider=provider)
    if provider == ModelProvider.CLOUDFLARE_WORKERS_AI.value:
        cloudflare_error = _map_cloudflare_openai_error(error, provider)
        if cloudflare_error is not None:
            return cloudflare_error
    if provider == ModelProvider.VERCEL_AI_GATEWAY.value:
        vercel_error = _map_vercel_ai_gateway_openai_error(error, provider)
        if vercel_error is not None:
            return vercel_error
    status_code = getattr(error, "status_code", None)
    if status_code is not None:
        if status_code == 400:
            if getattr(error, "code", None) == "context_length_exceeded":
                return LLMContextWindowExceededError(message=f"OpenAI APIError: {str(error)}", provider=provider)
            return LLMInvalidRequestError(message=f"OpenAI APIError: {str(error)}", provider=provider)
        elif status_code == 401:
            return LLMAuthenticationError(message=f"OpenAI APIError: {str(error)}", provider=provider)
        elif status_code == 403:
            return LLMPermissionDeniedError(message=f"OpenAI APIError: {str(error)}", provider=provider)
        elif status_code == 404:
            return LLMNotFoundError(message=f"OpenAI APIError: {str(error)}", provider=provider)
        elif status_code == 408:
            return LLMTimeout(message=f"OpenAI APIError: {str(error)}", provider=provider)
        elif status_code == 409:
            return LLMInternalServerError(message=f"OpenAI APIError: {str(error)}", provider=provider)
        elif status_code == 413:
            # Gateways answer an oversized body with an HTML page (DeepSeek's
            # openresty does); the page is not worth showing.
            return LLMInvalidRequestError(
                message="OpenAI APIError: Error code: 413 - the request body was too large for this provider "
                "(images are downscaled automatically; very long tool output can still exceed the limit)",
                provider=provider,
            )
        elif status_code == 422:
            return LLMUnprocessableEntityError(message=f"OpenAI APIError: {str(error)}", provider=provider)
        elif status_code == 429:
            return LLMRateLimitError(message=f"OpenAI APIError: {str(error)}", provider=provider)
        elif isinstance(status_code, int) and 500 <= status_code <= 599:
            return LLMInternalServerError(message=f"OpenAI APIError: {str(error)}", provider=provider)

    # Transport failures (a stalled streaming read hitting the per-request timeout, a
    # dropped/reset connection) are retryable. APITimeoutError subclasses APIConnectionError,
    # so check the timeout case first for the more specific error/message.
    if isinstance(error, OpenAIAPITimeoutError):
        return LLMTimeout(message=f"OpenAI APIError: {str(error)}", provider=provider)
    if isinstance(error, OpenAIAPIConnectionError):
        return LLMConnectionError(message=f"OpenAI APIError: {str(error)}", provider=provider)

    return LLMError(message=f"OpenAI APIError: {str(error)}", provider=provider)


def map_google_errors(error: "GoogleAPIError", provider: str | None = None) -> LLMError:
    provider = provider or ModelProvider.GOOGLE.value
    if hasattr(error, "status"):
        if error.status == 400:
            return LLMInvalidRequestError(message=f"GoogleAPIError: {str(error)}", provider=provider)
        elif error.status == 403:
            return LLMPermissionDeniedError(message=f"GoogleAPIError: {str(error)}", provider=provider)
        elif error.status == 429:
            return LLMRateLimitError(message=f"GoogleAPIError: {str(error)}", provider=provider)
        elif error.status == 500:
            return LLMInternalServerError(message=f"GoogleAPIError: {str(error)}", provider=provider)

    return LLMError(message=f"Google APIError: {str(error)}", provider=provider)


def map_anthropic_errors(error: "AnthropicError", provider: str | None = None) -> LLMError:
    from anthropic import (
        APIConnectionError as AnthropicAPIConnectionError,
        APIStatusError as AnthropicAPIStatusError,
        APITimeoutError as AnthropicAPITimeoutError,
        InternalServerError as AnthropicInternalServerError,
    )

    provider = provider or ModelProvider.ANTHROPIC.value
    context_window_phrases = (
        "exceeded model token limit",
        "context window",
        "maximum context length",
        "prompt is too long",
    )

    if (
        _is_billing_status(error)
        or _is_billing_message(_anthropic_body_error_message(error))
        or _is_billing_message(str(error))
    ):
        return LLMBillingError(message=f"AnthropicError: {str(error)}", provider=provider)

    if type(error) is AnthropicAPIStatusError:
        try:
            error_data = error.body
            if isinstance(error_data, dict) and "error" in error_data:
                error_info = error_data["error"]
                error_type = error_info.get("type")
                error_message = (error_info.get("message") or "").strip()
                error_message_lower = error_message.lower()

                # Keep internal/server overload handling by type
                if error_type in ["overloaded_error", "api_error"]:
                    return LLMInternalServerError(message=f"AnthropicError: {str(error)}", provider=provider)

                if any(phrase in error_message_lower for phrase in context_window_phrases):
                    return LLMContextWindowExceededError(message=f"AnthropicError: {str(error)}", provider=provider)

                # Special case: content filtering block should be mapped to content policy violation
                if (
                    error_type == "invalid_request_error"
                    and error_message == "Output blocked by content filtering policy"
                ):
                    return LLMContentPolicyViolationError(message=f"AnthropicError: {str(error)}", provider=provider)

        except Exception:
            pass

    if type(error) is AnthropicInternalServerError:
        return LLMInternalServerError(message=f"AnthropicError: {str(error)}", provider=provider)

    status_code = getattr(error, "status_code", None)
    if status_code is not None:
        if status_code == 400:
            error_text = str(error).lower()
            if any(phrase in error_text for phrase in context_window_phrases):
                return LLMContextWindowExceededError(message=f"AnthropicError: {str(error)}", provider=provider)
            return LLMInvalidRequestError(message=f"AnthropicError: {str(error)}", provider=provider)
        elif status_code == 401:
            return LLMAuthenticationError(message=f"AnthropicError: {str(error)}", provider=provider)
        elif status_code == 403:
            return LLMPermissionDeniedError(message=f"AnthropicError: {str(error)}", provider=provider)
        elif status_code == 404:
            return LLMNotFoundError(message=f"AnthropicError: {str(error)}", provider=provider)
        elif status_code == 413:
            return LLMContextWindowExceededError(message=f"AnthropicError: {str(error)}", provider=provider)
        if status_code == 429:
            return LLMRateLimitError(message=f"AnthropicError: {str(error)}", provider=provider)
        if status_code == 500:
            return LLMInternalServerError(message=f"AnthropicError: {str(error)}", provider=provider)
        if status_code == 529:
            return LLMInternalServerError(message=f"AnthropicError: {str(error)}", provider=provider)

    # Transport failures (a stalled streaming read hitting the per-request timeout, a
    # dropped/reset connection) are retryable. APITimeoutError subclasses APIConnectionError,
    # so check the timeout case first for the more specific error/message.
    if isinstance(error, AnthropicAPITimeoutError):
        return LLMTimeout(message=f"AnthropicError: {str(error)}", provider=provider)
    if isinstance(error, AnthropicAPIConnectionError):
        return LLMConnectionError(message=f"AnthropicError: {str(error)}", provider=provider)

    return LLMError(message=f"AnthropicError: {str(error)}", provider=provider)


def map_tinker_errors(error: Exception, provider: str | None = None) -> Optional[LLMError]:
    """Map Tinker SDK errors by HTTP status when one is exposed.

    The Tinker SDK's exception surface is not documented as a stable taxonomy,
    so mapping is duck-typed on the status attribute; any error without one
    falls through to the generic mapping below. Tighten this once the SDK's
    exception classes stabilize.
    """
    status = getattr(error, "status_code", None)
    if status is None:
        status = getattr(error, "status", None)
    message = str(error)
    if isinstance(status, int):
        if status in (401, 403):
            return LLMAuthenticationError(message=f"Tinker auth error: {message}", provider=provider)
        if status == 402 or "billing" in message.lower():
            return LLMBillingError(message=f"Tinker billing error: {message}", provider=provider)
        if status == 429:
            return LLMRateLimitError(message=f"Tinker rate limit: {message}", provider=provider)
        if 400 <= status < 500:
            return LLMInvalidRequestError(message=f"Tinker request error: {message}", provider=provider)
        if status >= 500:
            return LLMInternalServerError(message=f"Tinker server error: {message}", provider=provider)
    return None


def _is_aiohttp_client_error(error: Exception) -> bool:
    """True when ``error`` is an ``aiohttp.ClientError``.

    aiohttp only backs the messaging gateway's Telegram adapter, so importing it
    here loaded ~110 ms of aiohttp into every CLI start for a mapper that runs on
    the error path. An aiohttp exception cannot exist unless its class was
    already imported, so resolve it from ``sys.modules`` like the SDK gates below.
    """
    module = sys.modules.get("aiohttp")
    client_error = getattr(module, "ClientError", None)
    return isinstance(client_error, type) and isinstance(error, client_error)


def _is_httpx_error(error: Exception, name: str) -> bool:
    """True when ``error`` is the named ``httpx`` exception class.

    The LLM clients and their SDKs import httpx themselves, so the mapper only
    sees an httpx exception after it is loaded; importing it here cost ~50 ms of
    h11/SSL setup on every CLI start.
    """
    module = sys.modules.get("httpx")
    error_type = getattr(module, name, None)
    return isinstance(error_type, type) and isinstance(error, error_type)


def map_to_llm_error(error: Exception, provider: str | None = None) -> LLMError:
    """Map any exception to a standardized LLM error.

    This function provides a single point of control for converting any exception
    type into an appropriate LLMError subclass. It ensures that only LLMError
    exceptions escape from the LLM client layer.

    Args:
        error: The exception to map
        provider: Optional provider name for context

    Returns:
        An appropriate LLMError subclass instance
    """
    # If already an LLM error, return as-is
    if isinstance(error, LLMError):
        return error

    # Map provider-specific errors using existing functions. An error can only be
    # an instance of a vendor SDK's exception type if that SDK has been imported
    # (i.e. that provider is in use), so gate each check on sys.modules. This keeps
    # the error path from importing SDKs the session never loaded.
    if "openai" in sys.modules:
        from openai import OpenAIError

        if isinstance(error, OpenAIError):
            return map_openai_errors(error, provider=provider)
    if "google.genai" in sys.modules:
        try:
            from google.genai.errors import APIError as GoogleAPIError
        except ImportError:
            GoogleAPIError = None
        if GoogleAPIError is not None and isinstance(error, GoogleAPIError):
            return map_google_errors(error, provider=provider)
    if "anthropic" in sys.modules:
        from anthropic import AnthropicError

        if isinstance(error, AnthropicError):
            return map_anthropic_errors(error, provider=provider)
    if "tinker" in sys.modules:
        mapped = map_tinker_errors(error, provider=provider)
        if mapped is not None:
            return mapped

    # Map common Python exceptions
    if isinstance(error, ValueError):
        return LLMInvalidRequestError(message=f"Invalid parameter: {str(error)}", provider=provider)
    elif _is_httpx_error(error, "TimeoutException"):
        # Read/connect/pool/write timeouts (e.g. a stalled streaming read). Check before
        # the broader TransportError below; LLMTimeout is an LLMConnectionError subclass.
        return LLMTimeout(message=f"Request timeout: {str(error)}", provider=provider)
    elif isinstance(error, (TimeoutError, asyncio.TimeoutError)):
        return LLMTimeout(message=f"Request timeout: {str(error)}", provider=provider)
    elif isinstance(error, ConnectionError):
        return LLMConnectionError(message=f"Connection error: {str(error)}", provider=provider)
    elif _is_aiohttp_client_error(error):
        return LLMConnectionError(message=f"HTTP client error: {str(error)}", provider=provider)
    elif _is_httpx_error(error, "TransportError"):
        # Connect/read/protocol/reset errors — transient transport failures (e.g. a dropped
        # streaming connection), so retryable.
        return LLMConnectionError(message=f"HTTPX transport error: {str(error)}", provider=provider)
    elif isinstance(error, KeyError):
        return LLMInvalidRequestError(message=f"Missing required parameter: {str(error)}", provider=provider)
    elif isinstance(error, TypeError):
        return LLMInvalidRequestError(message=f"Invalid parameter type: {str(error)}", provider=provider)
    elif isinstance(error, RuntimeError):
        return LLMInternalServerError(message=f"Runtime error: {str(error)}", provider=provider)

    # Default fallback for any other exception
    return LLMError(message=f"Unexpected error ({type(error).__name__}): {str(error)}", provider=provider)
