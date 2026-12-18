import warnings
from typing import Any, AsyncContextManager, List, Optional, cast

from google.genai import Client as genai_client
from google.genai import types as genai_types

from ..models import Message, MessageChunk, MessageHistory, ToolDefinition
from ..specs import build_thinking_request_params, get_model_specs
from ..tool_execution_ids import ToolExecutionIdRegistry
from ..accounting import UsageObservation, publish_observation
from ..usage import attach_normalized_usage, google_usage_metadata, observation_from_metadata
from .base import BaseLLMProvider
from .models import GenerationParams, TokenCount


class GoogleStreamWrapper:
    def __init__(self, gemini_stream, model: Optional[str] = None):
        self.gemini_stream = gemini_stream
        self.model = model
        # ``self.final_content += chunk`` is O(n^2): an instance attribute never gets
        # CPython's in-place concat, so long Gemini streams copy the whole buffer per chunk.
        self._content_parts: List[str] = []
        # Maps a running index -> (FunctionCall, thought_signature). The signature is a
        # part-level field (Gemini 3.x), so we read it off the parts, not chunk.function_calls.
        self.final_tool_calls = {}
        self._tool_call_index = 0
        self.stop_reason = None
        self.tool_execution_ids = ToolExecutionIdRegistry()
        self.usage_metadata: dict[str, Any] = {}

        self._closed = False
        self._usage_complete = False

    @property
    def final_content(self) -> str:
        return "".join(self._content_parts)

    def get_usage_observation(self) -> UsageObservation:
        return observation_from_metadata(self.usage_metadata, "google", self.model, complete=self._usage_complete)

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if hasattr(self.gemini_stream, "aclose"):
            await self.gemini_stream.aclose()

        self._closed = True
        return False

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._closed:
            raise StopAsyncIteration

        try:
            chunk = await self.gemini_stream.__anext__()

            usage = getattr(chunk, "usage_metadata", None)
            if usage is not None:
                self.usage_metadata.update(google_usage_metadata(usage))
            resolved = getattr(chunk, "model_version", None)
            if isinstance(resolved, str):
                self.usage_metadata["resolved_model"] = resolved
            content = chunk.text or ""
            if content:
                self._content_parts.append(content)

            # Read function calls off the parts so we also capture each part's thought_signature
            # (Gemini 3.x requires it echoed back). Accumulate across chunks with a running index.
            if not chunk.candidates:
                return MessageChunk(type="ignore", text="")
            candidate = chunk.candidates[0]
            if candidate.finish_reason:
                self._usage_complete = True
            if candidate.content and candidate.content.parts:
                for part in candidate.content.parts:
                    if part.function_call:
                        self.final_tool_calls[self._tool_call_index] = (part.function_call, part.thought_signature)
                        self._tool_call_index += 1

            self.stop_reason = candidate.finish_reason.value if candidate.finish_reason else None

            return MessageChunk.from_google(chunk)

        except StopAsyncIteration:
            self._usage_complete = True
            raise

    async def get_final_message(self):
        message = Message.from_google_stream(
            role="assistant",
            content=self.final_content,
            tool_calls=self.final_tool_calls,
            stop_reason=self.stop_reason,
            tool_execution_ids=self.tool_execution_ids,
        )
        message.usage_metadata.update(self.usage_metadata)
        message.usage_metadata["provider"] = "google"
        return attach_normalized_usage(message, "google", self.model, complete=self._usage_complete)


class GoogleProvider(BaseLLMProvider):
    def __init__(
        self,
        api_key: str,
        max_retries: int = 3,
        requests_per_minute: Optional[int] = None,
        tokens_per_minute: Optional[int] = None,
        base_url: Optional[str] = None,
    ):
        super().__init__(api_key, max_retries, requests_per_minute, tokens_per_minute, base_url)
        # Wire the google-genai client's built-in retry (exponential backoff) so transient
        # 429/5xx are retried like the other providers. attempts is total tries = retries + 1.
        self.async_client = genai_client(
            api_key=api_key,
            http_options=genai_types.HttpOptions(
                retry_options=genai_types.HttpRetryOptions(
                    attempts=max(1, max_retries + 1),
                    http_status_codes=[408, 429, 500, 502, 503, 504],
                )
            ),
        )

    async def aclose(self) -> None:
        await self.async_client.aio.aclose()
        self.async_client.close()

    @property
    def retry_decorator(self):
        """Get retry decorator with configured max retries"""
        return self.get_retry_decorator()

    def _prepare_thinking_config(
        self, model: str, params: Optional[GenerationParams]
    ) -> Optional[genai_types.ThinkingConfig]:
        if not params or not params.thinking:
            return None
        request_params = build_thinking_request_params("google", model, params.thinking)
        thinking_config = request_params.get("thinking_config")
        if not thinking_config:
            return None
        # The pinned SDK's forward-compatible enum accepts xhigh but warns about its missing named member.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"^xhigh is not a valid ThinkingLevel$",
                category=UserWarning,
                module=r"google\.genai(?:\.|$)",
            )
            return genai_types.ThinkingConfig(**thinking_config)

    def _prepare_generation_config(
        self,
        model: str,
        system: Message,
        params: GenerationParams,
    ) -> genai_types.GenerateContentConfig:
        config: dict[str, Any] = {
            "system_instruction": cast(Any, system.content[0]).text,
            "max_output_tokens": params.max_completion_tokens,
            "tools": [tool.to_google() for tool in params.tools] if params.tools else None,
            "thinking_config": self._prepare_thinking_config(model, params),
        }
        if get_model_specs("google", model).get("supports_temperature", True):
            config["temperature"] = params.temperature
        return genai_types.GenerateContentConfig(**config)

    async def count_tokens(
        self,
        messages: MessageHistory,
        system: Optional[Message] = None,
        model: Optional[str] = None,
        tools: Optional[List[ToolDefinition]] = None,
        **kwargs,
    ) -> TokenCount:
        """Count tokens for a list of messages using tiktoken

        Args:
            messages: List of messages to count tokens for
            system: Optional system message
            model: Optional model name to use for counting (defaults to gpt-4)

        Returns:
            TokenCount object with input token count
        """
        count = await self.async_client.aio.models.count_tokens(
            model=cast(str, model),
            contents=messages.to_google(),
        )

        return TokenCount(input_tokens=count.total_tokens or 0, output_tokens=None)

    async def stream(
        self,
        messages: MessageHistory,
        system: Optional[Message] = None,
        params: Optional[GenerationParams] = None,
        **kwargs,
    ) -> AsyncContextManager:
        """Generate a streaming response from Google

        Returns a coroutine that resolves to an async iterator.
        """
        model = kwargs["model"]
        assert system is not None and params is not None
        config = self._prepare_generation_config(model, system, params)

        await self.rate_limiter.acquire()

        # NOTE: no per-request streaming read timeout here. Unlike the httpx-based
        # providers (see kolega_code/llm/timeouts.py), google-genai's HttpOptions exposes
        # only a single *total-request* timeout, not a per-read (inter-chunk) one. A total
        # bound would wrongly cut legitimately long streams, so bounding a silent stall on
        # Google would require an inactivity watchdog around the loop instead. Left as-is
        # until a Google stall is actually observed.
        return GoogleStreamWrapper(
            await self.async_client.aio.models.generate_content_stream(
                model=model, contents=messages.to_google(), config=config
            ),
            model=str(model),
        )

    async def generate(
        self,
        messages: MessageHistory,
        system: Optional[Message] = None,
        params: Optional[GenerationParams] = None,
        **kwargs,
    ) -> Message:
        model = kwargs["model"]
        assert system is not None and params is not None
        config = self._prepare_generation_config(model, system, params)

        await self.rate_limiter.acquire()

        response = await self.async_client.aio.models.generate_content(
            model=model, contents=messages.to_google(), config=config
        )

        metadata = google_usage_metadata(getattr(response, "usage_metadata", None))
        resolved = getattr(response, "model_version", None)
        if isinstance(resolved, str):
            metadata["resolved_model"] = resolved
        publish_observation(observation_from_metadata(metadata, "google", str(model), complete=True))
        message = Message.from_google(response)
        message.usage_metadata.update(metadata)
        return attach_normalized_usage(message, "google", str(model))
