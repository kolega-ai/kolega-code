import sys
from abc import ABC, abstractmethod
from typing import Any, AsyncContextManager, Dict, List, Optional

from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from ..models import Message, MessageHistory, ToolDefinition
from ..ratelimit import RateLimiter
from .models import GenerationParams, TokenCount


def _retryable_api_error_types() -> tuple:
    """Vendor SDK ``APIError`` classes for the SDKs that are actually loaded.

    Importing a provider loads only its own vendor SDK; the others are kept
    unimported to hold down startup memory. An exception can only originate from
    a loaded SDK, so gating on ``sys.modules`` lets us build the retry predicate
    without importing SDKs the session never uses.
    """
    types: List[type] = []
    if "anthropic" in sys.modules:
        from anthropic import APIError as AnthropicAPIError

        types.append(AnthropicAPIError)
    if "openai" in sys.modules:
        from openai import APIError as OpenAIAPIError

        types.append(OpenAIAPIError)
    if "google.genai" in sys.modules:
        try:
            from google.genai.errors import APIError as GeminiAPIError

            types.append(GeminiAPIError)
        except ImportError:
            pass
    return tuple(types)


class BaseLLMProvider(ABC):
    """Abstract base class defining the interface for LLM providers"""

    def __init__(
        self,
        api_key: str,
        max_retries: int = 3,
        requests_per_minute: Optional[int] = None,
        tokens_per_minute: Optional[int] = None,
        base_url: Optional[str] = None,
    ):
        self.api_key = api_key
        self.max_retries = max_retries
        self.rate_limiter = RateLimiter(requests_per_minute, tokens_per_minute)
        self.base_url = base_url

    async def aclose(self) -> None:
        """Release the vendor client's pooled connections.

        Idempotent and safe before first use. A provider sets ``async_client`` to
        its vendor client (``None`` when the SDK manages its own transport), and
        overrides this when closing takes more than that client's ``close``/``aclose``.
        """
        client = getattr(self, "async_client", None)
        if client is None:
            return
        closer = getattr(client, "close", None) or getattr(client, "aclose", None)
        if closer is not None:
            await closer()

    @abstractmethod
    async def count_tokens(
        self,
        messages: MessageHistory,
        system: Optional[Message] = None,
        model: Optional[str] = None,
        tools: Optional[List[ToolDefinition]] = None,
        **kwargs,
    ) -> TokenCount:
        pass

    @abstractmethod
    def stream(
        self,
        messages: MessageHistory,
        system: Optional[Message] = None,
        params: Optional[GenerationParams] = None,
        **kwargs,
    ) -> AsyncContextManager:
        pass

    @abstractmethod
    async def generate(
        self,
        messages: MessageHistory,
        system: Optional[Message] = None,
        params: Optional[GenerationParams] = None,
        **kwargs,
    ) -> Message:
        pass

    def _prepare_generation_params(self, params: Optional[GenerationParams] = None) -> Dict[str, Any]:
        """Convert common parameters to provider-specific format"""
        return {}

    def get_retry_decorator(self):
        """Get retry decorator with exponential backoff"""
        return retry(
            stop=stop_after_attempt(self.max_retries),
            wait=wait_exponential(multiplier=1, min=4, max=10),
            retry=retry_if_exception_type(_retryable_api_error_types()),
        )
