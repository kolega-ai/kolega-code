"""Client library for interacting with Large Language Model (LLM) providers.

This module provides a unified interface for making requests to various LLM services
including Anthropic, OpenAI, and Google. The main class LLMClient handles:

- Provider-specific API initialization and authentication
- Rate limiting and retry logic
- Message formatting and parsing
- Streaming and non-streaming completions
- Token counting and budget management
- Tool/function calling capabilities

The client abstracts away provider differences to give applications a clean, consistent
API for using any supported LLM service interchangeably.

Example:
    client = LLMClient(
        provider='openai',
        api_key='sk-...',
        max_retries=3,
        requests_per_minute=60
    )

    response = await client.generate(
        messages=message_history,
        system=system_message,
        temperature=0.7
    )

The module also provides supporting classes and types for working with messages,
tools, and provider-specific parameters in a standardized way.
"""

import contextlib
import dataclasses
import inspect
import os
from types import TracebackType
from typing import TYPE_CHECKING, Any, AsyncContextManager, Coroutine, Dict, List, Mapping, Optional, Union

from . import bedrock, cloudflare_workers_ai
from .exceptions import LLMContextWindowExceededError, map_to_llm_error
from .ledger import LedgerStreamAdapter, UsageLedger, describe_error
from .accounting import observe_usage
from .models import Message, MessageHistory, ToolDefinition
from .providers.models import GenerationParams, TokenCount
from .specs import validate_thinking_effort
from kolega_code.auth import constants as chatgpt_constants

if TYPE_CHECKING:
    # Provider classes are imported lazily in _initialize_provider so a session
    # only loads the vendor SDK for the provider it actually uses (each provider
    # module imports its own SDK at module load).
    from .providers.anthropic import AnthropicProvider
    from .providers.bedrock import BedrockProvider
    from .providers.google import GoogleProvider
    from .providers.mistral import MistralProvider
    from .providers.openai import OpenAIProvider
    from .providers.tinker import TinkerProvider


# Built-in providers served by the Chat Completions OpenAIProvider. Only these
# (and custom openai_chat endpoints) accept caller-supplied default headers.
_CHAT_COMPLETIONS_PROVIDERS = frozenset(
    {
        "together",
        "groq",
        "fireworks",
        "llama",
        "xai",
        "dashscope",
        "ollama_cloud",
        "openrouter",
        "vercel_ai_gateway",
        cloudflare_workers_ai.PROVIDER,
        "refuseless",
    }
)


async def aclose_client(client: Any) -> None:
    """Await ``client.aclose()`` when it is an async method.

    ``AgentContext.create_llm_client`` and ``test_model_connection``'s
    ``client_factory`` are injection seams, so the object may be a stand-in
    without the close contract; such objects are left alone.
    """
    aclose = getattr(client, "aclose", None)
    if inspect.iscoroutinefunction(aclose):
        await aclose()


class LLMClient:
    """A unified client for interacting with different LLM providers.

    This class provides a consistent interface for making requests to various LLM providers
    including Anthropic, OpenAI, Google, and others. It handles:

    - Provider-specific API initialization and authentication
    - Rate limiting and retry logic
    - Message formatting and parsing
    - Streaming and non-streaming completions
    - Token counting and budget management
    - Tool/function calling capabilities

    The client abstracts away provider differences to give a clean, unified API for
    applications to use any supported LLM service interchangeably.
    """

    def __init__(
        self,
        provider: str,
        api_key: str,
        max_retries: int = 3,
        requests_per_minute: Optional[int] = None,
        tokens_per_minute: Optional[int] = None,
        token_manager: Optional[Any] = None,
        model: Optional[str] = None,
        usage_ledger: Optional[UsageLedger] = None,
        trace_sink: Optional[Any] = None,
        trace_logprobs: bool = True,
        trace_extra_body: Optional[Mapping[str, Any]] = None,
        context_window_tokens: Optional[int] = None,
        max_output_tokens: Optional[int] = None,
        base_url: Optional[str] = None,
        api_style: Optional[str] = None,
        default_headers: Optional[Mapping[str, str]] = None,
        region: Optional[str] = None,
    ):
        if (context_window_tokens is None) != (max_output_tokens is None):
            raise ValueError("context_window_tokens and max_output_tokens must be supplied together")
        self.provider_name = provider.lower()
        self._api_key = api_key  # Store API key privately
        # Refreshing OAuth token manager, used only by the ChatGPT-subscription provider.
        self._token_manager = token_manager
        # Strict per-run context budget (the paired AgentConfig fields, propagated
        # by AgentContext.create_llm_client). When set, generate()/stream() cap the
        # output maximum at max_output_tokens and reject, before any provider call,
        # a request whose counted input exceeds context_window_tokens - output.
        self._context_window_tokens = context_window_tokens
        self._max_output_tokens = max_output_tokens
        # Optional structured trace sink (Tinker native sampling and local/custom
        # OpenAI-compatible Chat Completions endpoints). Ignored elsewhere.
        self._trace_sink = trace_sink
        self._trace_logprobs = trace_logprobs
        self._trace_extra_body: Optional[Dict[str, Any]] = (
            dict(trace_extra_body) if trace_extra_body is not None else None
        )
        # Process-wide usage accounting; every invocation on this client settles
        # into it exactly once (see kolega_code/llm/ledger.py). None disables it.
        self._usage_ledger = usage_ledger
        self._model = model
        self.provider = self._initialize_provider(
            provider,
            max_retries=max_retries,
            requests_per_minute=requests_per_minute,
            tokens_per_minute=tokens_per_minute,
            base_url=base_url,
            api_style=api_style,
            default_headers=default_headers,
            region=region,
        )

    async def aclose(self) -> None:
        """Close the provider's connections; the client is unusable afterwards.

        Call it on the event loop that made the requests, before that loop ends.
        """
        await self.provider.aclose()

    async def __aenter__(self) -> "LLMClient":
        return self

    async def __aexit__(
        self,
        exc_type: Optional[type[BaseException]],
        exc_val: Optional[BaseException],
        exc_tb: Optional[TracebackType],
    ) -> None:
        if exc_type is None:
            await self.aclose()
        else:
            with contextlib.suppress(Exception):
                await self.aclose()

    @staticmethod
    def _provider_class(provider: str):
        """Import and return the provider class for ``provider`` (lazy).

        Each provider module imports its own vendor SDK at module load, so we
        import only the one this session uses. This keeps the unused vendor SDKs
        (each tens of MB) out of the process. Returns ``None`` for an unknown
        provider so the caller can raise a clear error.
        """
        p = provider.lower()
        if p in ("anthropic", "moonshot", "minimax", "zai", "kimi_coding", "thinking_machines"):
            from .providers.anthropic import AnthropicProvider

            return AnthropicProvider
        if p == bedrock.PROVIDER:
            from .providers.bedrock import BedrockProvider

            return BedrockProvider
        if p == "openai":
            # api-key OpenAI uses the Responses API (gpt-5.x reject tools +
            # reasoning_effort on Chat Completions).
            from .providers.openai_responses import OpenAIResponsesProvider

            return OpenAIResponsesProvider
        if p == "deepseek":
            from .providers.deepseek_responses import DeepSeekResponsesProvider

            return DeepSeekResponsesProvider
        if p == "perplexity_agent":
            from .providers.perplexity_responses import PerplexityResponsesProvider

            return PerplexityResponsesProvider
        if p in _CHAT_COMPLETIONS_PROVIDERS:
            from .providers.openai import OpenAIProvider

            return OpenAIProvider
        if p == "google":
            from .providers.google import GoogleProvider

            return GoogleProvider
        if p == "mistral":
            from .providers.mistral import MistralProvider

            return MistralProvider
        if p == "tinker":
            from .providers.tinker import TinkerProvider

            return TinkerProvider
        return None

    def _initialize_provider(
        self,
        provider: str,
        max_retries: int = 3,
        requests_per_minute: Optional[int] = None,
        tokens_per_minute: Optional[int] = None,
        base_url: Optional[str] = None,
        api_style: Optional[str] = None,
        default_headers: Optional[Mapping[str, str]] = None,
        region: Optional[str] = None,
    ) -> "Union[AnthropicProvider, BedrockProvider, OpenAIProvider, GoogleProvider, MistralProvider, TinkerProvider]":
        """Initialize the appropriate LLM provider based on the provider name.

        Args:
            provider (str): Name of the LLM provider to initialize (e.g. 'anthropic', 'openai', 'google')
            max_retries (int, optional): Maximum number of retries for failed API calls. Defaults to 3.
            requests_per_minute (int, optional): Maximum number of requests allowed per minute. Defaults to None.
            tokens_per_minute (int, optional): Maximum number of tokens allowed per minute. Defaults to None.

        Returns:
            Union[AnthropicProvider, OpenAIProvider, GoogleProvider]: Initialized provider instance

        Raises:
            LLMError: If an unsupported provider name is specified or initialization fails
        """
        try:
            headers = dict(default_headers or {})
            # Custom endpoints: the provider value is "custom:<id>" and the wire
            # dialect comes from api_style, resolved by the config layer.
            if provider.lower().startswith("custom:"):
                if not base_url or not api_style:
                    raise ValueError(f"Custom endpoint provider {provider} requires base_url and api_style.")
                if headers and api_style != "openai_chat":
                    raise ValueError(f"default_headers are only supported for Chat Completions providers ({provider}).")
                extra_kwargs: Dict[str, Any] = {"default_headers": headers} if headers else {}
                if api_style == "openai_chat":
                    from .providers.openai import OpenAIProvider as CustomProviderClass

                    extra_kwargs["trace_sink"] = self._trace_sink
                    extra_kwargs["trace_logprobs"] = self._trace_logprobs
                    extra_kwargs["trace_extra_body"] = self._trace_extra_body
                elif api_style == "openai_responses":
                    from .providers.openai_responses import OpenAIResponsesProvider as CustomProviderClass
                elif api_style == "anthropic":
                    from .providers.anthropic import AnthropicProvider as CustomProviderClass
                else:
                    raise ValueError(f"Unsupported api_style {api_style!r} for custom endpoint {provider}.")
                return CustomProviderClass(
                    # Keyless local servers still require a non-empty credential at
                    # SDK construction; a dummy satisfies them (servers ignore it).
                    api_key=self._api_key or "local",
                    max_retries=max_retries,
                    requests_per_minute=requests_per_minute,
                    tokens_per_minute=tokens_per_minute,
                    base_url=base_url,
                    provider_name=provider.lower(),
                    **extra_kwargs,
                )

            if headers and provider.lower() not in _CHAT_COMPLETIONS_PROVIDERS:
                raise ValueError(f"default_headers are only supported for Chat Completions providers ({provider}).")

            # ChatGPT-subscription OAuth provider: distinct base URL + Responses API,
            # authenticated by a refreshing token manager rather than an api key.
            if provider.lower() == chatgpt_constants.PROVIDER_KEY:
                if self._token_manager is None:
                    raise ValueError("ChatGPT provider requires sign-in; run /login chatgpt to sign in.")
                from .providers.chatgpt_oauth import ChatGPTOAuthProvider

                return ChatGPTOAuthProvider(
                    token_manager=self._token_manager,
                    max_retries=max_retries,
                    requests_per_minute=requests_per_minute,
                    tokens_per_minute=tokens_per_minute,
                    base_url=chatgpt_constants.INFERENCE_BASE_URL,
                    provider_name=chatgpt_constants.PROVIDER_KEY,
                )

            base_urls: Dict[str, str] = {
                "openai": "https://api.openai.com/v1/",
                "together": "https://api.together.xyz/v1",
                "groq": "https://api.groq.com/openai/v1",
                "fireworks": "https://api.fireworks.ai/inference/v1",
                "llama": "http://localhost:8000/v1",
                "google": "https://generativelanguage.googleapis.com",
                "mistral": "https://api.mistral.ai/v1/",
                "xai": "https://api.x.ai/v1",
                "dashscope": "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
                "moonshot": "https://api.moonshot.ai/anthropic",
                "zai": "https://api.z.ai/api/anthropic",
                "kimi_coding": "https://api.kimi.com/coding",
                # MiniMax's Anthropic-compatible endpoint (the vendor's recommended
                # path); the Anthropic SDK appends /v1/messages and
                # /v1/messages/count_tokens to this base. The China-mainland
                # platform (api.minimaxi.com) is a separate account system, reachable
                # through a custom endpoint if needed.
                "minimax": "https://api.minimax.io/anthropic",
                "ollama_cloud": "https://ollama.com/v1",
                "openrouter": "https://openrouter.ai/api/v1",
                "vercel_ai_gateway": "https://ai-gateway.vercel.sh/v1",
                # Responses-compatible; /v1/responses is an accepted alias of /v1/agent.
                "perplexity_agent": "https://api.perplexity.ai/v1",
                # Tinker's Anthropic-compatible endpoint: the Anthropic SDK appends
                # /v1/messages (and /v1/messages/count_tokens) to this base.
                "thinking_machines": "https://tinker.thinkingmachines.dev/services/tinker-prod/anthropic/api",
                "refuseless": "https://api.refuseless.com/v1",
            }

            provider_class = self._provider_class(provider)
            if not provider_class:
                raise ValueError(f"Unsupported provider: {provider}")

            if provider.lower() == cloudflare_workers_ai.PROVIDER:
                # Account-scoped URL. The env fallback exists for bare library/test
                # construction only; configured clients always pass base_url.
                if base_url is None:
                    env_kwargs = cloudflare_workers_ai.env_connection_kwargs(os.environ)
                    base_url = env_kwargs["base_url"]
                    headers = {**env_kwargs.get("default_headers", {}), **headers}
            else:
                base_url = base_urls.get(provider.lower())

            # Every provider class except GoogleProvider takes a provider_name (the
            # Anthropic/OpenAI/OpenAIResponses families share a class across several
            # provider keys and need it to disambiguate behavior).
            provider_kwargs: Dict[str, Any] = {}
            if provider.lower() != "google":
                provider_kwargs["provider_name"] = provider.lower()
            if provider.lower() == "tinker":
                provider_kwargs["trace_sink"] = self._trace_sink
            elif provider.lower() == "llama":
                provider_kwargs["trace_sink"] = self._trace_sink
                provider_kwargs["trace_logprobs"] = self._trace_logprobs
                provider_kwargs["trace_extra_body"] = self._trace_extra_body
            elif provider.lower() == bedrock.PROVIDER:
                provider_kwargs["region"] = region
                provider_kwargs["credential_provider"] = self._token_manager
            if headers:
                provider_kwargs["default_headers"] = headers

            return provider_class(
                api_key=(self._api_key or "local") if provider.lower() == "llama" else self._api_key,
                max_retries=max_retries,
                requests_per_minute=requests_per_minute,
                tokens_per_minute=tokens_per_minute,
                base_url=base_url,
                **provider_kwargs,
            )
        except Exception as e:
            raise map_to_llm_error(e, provider) from e

    async def count_tokens(
        self,
        messages: MessageHistory,
        system: Optional[Message] = None,
        tools: List[ToolDefinition] = [],
        **kwargs: Any,
    ) -> TokenCount:
        """Count tokens for a list of messages and optional system message.

        Args:
            messages (MessageHistory): The message history to count tokens for
            system (Optional[Message]): Optional system message to include in token count
            tools (List[ToolDefinition]): List of tool definitions to include in token count
            **kwargs (Dict[str, Any]): Additional provider-specific arguments

        Returns:
            TokenCount: Object containing input token count and optionally output token count
                       depending on provider capabilities

        Raises:
            LLMError: Any LLM-related error that occurs during token counting
        """
        try:
            model: Optional[str] = str(kwargs.pop("model", None))
            return await self.provider.count_tokens(
                messages=messages, system=system, model=model, tools=tools, **kwargs
            )
        except Exception as e:
            raise map_to_llm_error(e, self.provider_name) from e

    def _prepare_thinking_param(
        self, thinking: Optional[Union[int, str]] = None, model: Optional[str] = None
    ) -> Optional[str]:
        """Validate a model-specific thinking effort value."""
        if thinking is None:
            return None

        if isinstance(thinking, int):
            raise ValueError("Numeric thinking token budgets have been replaced by named thinking effort levels.")
        if not model:
            raise ValueError("A model is required when setting thinking effort.")
        return validate_thinking_effort(self.provider_name, model, thinking)

    @property
    def _has_run_context_budget(self) -> bool:
        return self._context_window_tokens is not None and self._max_output_tokens is not None

    async def _enforce_run_context_budget(
        self,
        messages: MessageHistory,
        system: Optional[Message],
        params: GenerationParams,
        kwargs: Dict[str, Any],
        precomputed_input_tokens: Optional[int],
    ) -> GenerationParams:
        """Apply the strict per-run context budget to one request.

        Returns the params to send: a copy of ``params`` carrying the effective
        output maximum (the smaller of the caller's request and the run-wide cap,
        or the run-wide cap when the caller requested none). The supplied params
        are never mutated. Raises LLMContextWindowExceededError before any
        provider generation when the request's input — the fully rendered
        request, counted with the same messages/system/tools/model and
        renderer-affecting thinking setting — exceeds
        ``context_window_tokens - effective_output`` (equality is allowed).
        ``precomputed_input_tokens`` is the caller's own count of this exact
        request (BaseAgent already counts its main-loop request for the context
        gauge); when given, no second count is performed.
        """
        assert self._context_window_tokens is not None and self._max_output_tokens is not None
        requested = params.max_completion_tokens
        effective_output = self._max_output_tokens if requested is None else min(requested, self._max_output_tokens)

        if precomputed_input_tokens is not None:
            input_tokens = precomputed_input_tokens
        else:
            counted = await self.provider.count_tokens(
                messages=messages,
                system=system,
                model=self._request_model(kwargs),
                tools=params.tools or [],
                thinking=params.thinking,
            )
            input_tokens = counted.input_tokens

        max_input = self._context_window_tokens - effective_output
        if input_tokens > max_input:
            raise LLMContextWindowExceededError(
                f"Request needs {input_tokens} input tokens, exceeding this run's maximum input of "
                f"{max_input} (context window {self._context_window_tokens} tokens minus "
                f"{effective_output} reserved output tokens).",
                provider=self.provider_name,
            )

        if effective_output == params.max_completion_tokens:
            return params
        return dataclasses.replace(params, max_completion_tokens=effective_output)

    async def generate(
        self,
        messages: MessageHistory,
        system: Optional[Message] = None,
        temperature: float = 1.0,
        max_completion_tokens: Optional[int] = None,
        tools: Optional[List[ToolDefinition]] = None,
        thinking: Optional[Union[int, str]] = None,
        params: Optional[GenerationParams] = None,
        hosted_web_search: bool = False,
        server_tools: Optional[List[str]] = None,
        *,
        _precomputed_input_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> Message:
        """Generate a complete response from the LLM provider.

        Args:
            messages (MessageHistory): The conversation history to generate from
            system (Optional[Message]): Optional system message to prepend
            temperature (float): Sampling temperature, higher is more random (default: 1.0)
            max_completion_tokens (Optional[int]): Maximum tokens to generate in response
            tools (Optional[List[Dict[str, Any]]]): List of tool definitions for function calling
            thinking (Optional[Union[int, str]]): Model-specific thinking effort string.
            params (Optional[GenerationParams]): Override all parameters with a GenerationParams object
            hosted_web_search (bool): Expose the provider's server-side web_search
                tool (Responses APIs only; ignored elsewhere).
            server_tools (Optional[List[str]]): Provider-executed server-side tools
                to enable (Perplexity Agent API; ignored elsewhere).
            _precomputed_input_tokens: Internal. The caller's own input count for
                this exact request; used by the strict per-run context budget to
                avoid counting the same request twice. Never forwarded to
                providers.
            **kwargs: Additional provider-specific parameters

        Returns:
            Message: The complete generated response message

        Raises:
            LLMError: Any LLM-related error that occurs during generation
        """
        try:
            if params is None:
                params = GenerationParams(
                    temperature=temperature,
                    max_completion_tokens=max_completion_tokens,
                    tools=tools,
                    thinking=self._prepare_thinking_param(
                        thinking, str(kwargs.get("model")) if kwargs.get("model") else None
                    ),
                    hosted_web_search=hosted_web_search,
                    server_tools=server_tools,
                )
            if self._has_run_context_budget:
                params = await self._enforce_run_context_budget(
                    messages, system, params, kwargs, _precomputed_input_tokens
                )
            if self._usage_ledger is None:
                return await self.provider.generate(messages, system, params, **kwargs)
            ledger = self._usage_ledger
            request_id = ledger.begin(
                self.provider_name, self._request_model(kwargs), self._pricing_context(params, kwargs)
            )
            try:
                with observe_usage(lambda evidence: ledger.record_observation(request_id, evidence)):
                    message = await self.provider.generate(messages, system, params, **kwargs)
            except BaseException as exc:
                # Includes CancelledError: a cancelled call may already have cost
                # tokens, so it settles as failed; propagation is unchanged (the
                # outer clause maps Exception only).
                self._usage_ledger.record_failure(request_id, describe_error(exc))
                raise
            self._usage_ledger.record_response(request_id, getattr(message, "usage", None), message=message)
            return message
        except Exception as e:
            raise map_to_llm_error(e, self.provider_name) from e

    def stream(
        self,
        messages: MessageHistory,
        system: Optional[Message] = None,
        temperature: float = 1.0,
        max_completion_tokens: Optional[int] = None,
        tools: Optional[List[ToolDefinition]] = None,
        thinking: Optional[Union[int, str]] = None,
        params: Optional[GenerationParams] = None,
        hosted_web_search: bool = False,
        server_tools: Optional[List[str]] = None,
        *,
        _precomputed_input_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> Union[AsyncContextManager[Any], Coroutine[Any, Any, AsyncContextManager[Any]]]:
        """Generate a streaming response from the LLM provider.

        Args:
            messages (MessageHistory): The conversation history to generate from
            system (Optional[Message]): Optional system message to prepend
            temperature (float): Sampling temperature, higher is more random (default: 1.0)
            max_completion_tokens (Optional[int]): Maximum tokens to generate in response
            tools (Optional[List[Dict[str, Any]]]): List of tool definitions for function calling
            thinking (Optional[Union[int, str]]): Model-specific thinking effort string.
            params (Optional[GenerationParams]): Override all parameters with a GenerationParams object
            hosted_web_search (bool): Expose the provider's server-side web_search
                tool (Responses APIs only; ignored elsewhere).
            server_tools (Optional[List[str]]): Provider-executed server-side tools
                to enable (Perplexity Agent API; ignored elsewhere).
            _precomputed_input_tokens: Internal. The caller's own input count for
                this exact request; used by the strict per-run context budget to
                avoid counting the same request twice. Never forwarded to
                providers.
            **kwargs: Additional provider-specific parameters

        Returns:
            AsyncContextManager: A context manager that yields message chunks when streamed

        Raises:
            LLMError: Any LLM-related error that occurs during stream initialization
        """
        try:
            if params is None:
                params = GenerationParams(
                    temperature=temperature,
                    max_completion_tokens=max_completion_tokens,
                    tools=tools,
                    thinking=self._prepare_thinking_param(
                        thinking, str(kwargs.get("model")) if kwargs.get("model") else None
                    ),
                    hosted_web_search=hosted_web_search,
                    server_tools=server_tools,
                )

            if self._has_run_context_budget:
                # The budget check is async (token counting), and stream() is not:
                # defer both into a coroutine so the over-limit error surfaces when
                # the caller awaits — still before any provider generation.
                return self._budgeted_stream(messages, system, params, kwargs, _precomputed_input_tokens)

            # Return the appropriate stream type for the provider
            if self._usage_ledger is None:
                return self.provider.stream(messages, system, params, **kwargs)
            return self._ledgered_stream(
                lambda: self.provider.stream(messages, system, params, **kwargs),
                self._request_model(kwargs),
                params,
                kwargs,
            )
        except Exception as e:
            raise map_to_llm_error(e, self.provider_name) from e

    async def _budgeted_stream(
        self,
        messages: MessageHistory,
        system: Optional[Message],
        params: GenerationParams,
        kwargs: Dict[str, Any],
        precomputed_input_tokens: Optional[int],
    ) -> AsyncContextManager[Any]:
        """Enforce the run context budget, then open the provider stream.

        Runs when the caller awaits the stream — the point the request starts —
        so the over-limit error is raised before any provider generation.
        """
        params = await self._enforce_run_context_budget(messages, system, params, kwargs, precomputed_input_tokens)
        if self._usage_ledger is not None:
            return await self._ledgered_stream(
                lambda: self.provider.stream(messages, system, params, **kwargs),
                self._request_model(kwargs),
                params,
                kwargs,
            )
        inner = self.provider.stream(messages, system, params, **kwargs)
        if inspect.iscoroutine(inner):
            return await inner
        return inner

    def _request_model(self, kwargs: Dict[str, Any]) -> Optional[str]:
        model = kwargs.get("model")
        return str(model) if model else self._model

    def _pricing_context(self, params: GenerationParams, kwargs: Dict[str, Any]) -> dict[str, Any]:
        context = {
            key: kwargs[key]
            for key in ("service_tier", "region", "route", "billing_surface")
            if key in kwargs and isinstance(kwargs[key], (str, int, bool))
        }
        context["hosted_web_search"] = params.hosted_web_search
        context["tools"] = list(params.server_tools or [])
        if params.hosted_web_search and "web_search" not in context["tools"]:
            context["tools"].append("web_search")
        base_model = getattr(self.provider, "_base_model", None)
        if isinstance(base_model, str):
            context["base_model"] = base_model
        return context

    async def _ledgered_stream(
        self, factory: Any, model: Optional[str], params: GenerationParams, kwargs: Dict[str, Any]
    ) -> LedgerStreamAdapter:
        # Runs when the CALLER awaits the stream — the point the request starts.
        assert self._usage_ledger is not None
        ledger = self._usage_ledger
        request_id = ledger.begin(self.provider_name, model, self._pricing_context(params, kwargs))
        try:
            with observe_usage(lambda evidence: ledger.record_observation(request_id, evidence)):
                inner = factory()
                wrapper = await inner if inspect.isawaitable(inner) else inner
        except BaseException as exc:
            # Stream-setup errors propagate unmapped today; that is preserved.
            self._usage_ledger.record_failure(request_id, describe_error(exc))
            raise
        return LedgerStreamAdapter(wrapper, self._usage_ledger, request_id)
