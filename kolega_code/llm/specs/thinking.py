from typing import Any, Dict, Optional

from .accessors import (
    _provider_value,
    default_thinking_effort,
    get_model_specs,
    get_thinking_effort_spec,
    prior_reasoning_is_replayable,
    thinking_effort_options,
)

# "auto" resolves at serialization time to the field the server emitted reasoning in.
REASONING_REPLAY_VALUES = ("auto", "reasoning_content", "reasoning", "off")


def validate_thinking_effort(provider: str, model_name: str, effort: Optional[Any]) -> Optional[str]:
    """Validate and normalize a model-specific thinking effort value."""
    if effort is None:
        return None

    effort_value = effort.value if hasattr(effort, "value") else effort
    normalized = str(effort_value).strip().lower()
    if not normalized:
        return None

    options = thinking_effort_options(provider, model_name)
    provider_str = _provider_value(provider)
    if not options:
        raise ValueError(f"Model {model_name} from provider {provider_str} does not support thinking effort.")
    if normalized not in options:
        valid = ", ".join(options)
        raise ValueError(
            f"Unsupported thinking effort '{effort}' for {provider_str}/{model_name}. Valid values: {valid}"
        )
    return normalized


def normalize_thinking_effort(provider: str, model_name: str, effort: Optional[Any]) -> Optional[str]:
    """Validate an explicit effort or return the model default when no effort is set."""
    if effort is None or not str(effort).strip():
        return default_thinking_effort(provider, model_name)
    return validate_thinking_effort(provider, model_name, effort)


def build_thinking_request_params(provider: str, model_name: str, effort: Optional[Any]) -> Dict[str, Any]:
    """Convert a model-specific effort value into provider request parameters."""
    normalized = validate_thinking_effort(provider, model_name, effort)
    if normalized is None:
        return {}

    spec = get_thinking_effort_spec(provider, model_name)
    if spec is None:
        return {}

    if spec.mode == "anthropic_adaptive_effort":
        return {
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": normalized},
        }

    if spec.mode == "bedrock_converse_effort":
        # Converse's first-class effort knob. Claude additionally needs thinking enabled
        # through the model-native passthrough, since effort is capped at "high" while
        # thinking is disabled.
        if normalized == "none":
            return {"additionalModelRequestFields": {"thinking": {"type": "disabled"}}}
        params: Dict[str, Any] = {"outputConfig": {"effort": normalized}}
        if get_model_specs(provider, model_name).get("bedrock_family") == "anthropic":
            params["additionalModelRequestFields"] = {"thinking": {"type": "adaptive"}}
        return params

    if spec.mode == "tinker_effort":
        # Thinking Machines (Tinker) Anthropic-compatible endpoint: effort rides
        # in the Tinker-specific output_config.effort field ("low".."max"; "max"
        # behaves like "xhigh"). Reasoning is on by default; the documented way
        # to turn it off is thinking={"type": "disabled"} (Anthropic's
        # thinking.budget_tokens is accepted for wire compatibility but ignored).
        if normalized == "none":
            return {"thinking": {"type": "disabled"}}
        return {"output_config": {"effort": normalized}}

    if spec.mode == "tinker_native_effort":
        # Native Tinker SamplingClient: there is no request-level effort
        # parameter — thinking is a renderer property (tml-renderers effort
        # float for Inkling, thinking/disable-thinking renderer variants for
        # cookbook models). The provider consumes the named effort to select
        # and configure the renderer at request time.
        return {"tinker_effort": normalized}

    if spec.mode == "zai_effort":
        # Z.AI GLM toggles thinking via {"thinking": {"type": "enabled"|"disabled"}}.
        if normalized == "none":
            return {"thinking": {"type": "disabled"}}
        params: Dict[str, Any] = {"thinking": {"type": "enabled"}}
        if normalized != "auto":
            params["output_config"] = {"effort": normalized}
        return params

    if spec.mode == "moonshot_toggle":
        if normalized == "none":
            return {"thinking": {"type": "disabled"}}
        return {"thinking": {"type": "enabled"}}

    if spec.mode == "moonshot_reasoning_effort":
        # Moonshot's standard API expects this as a top-level request field.
        # Kolega currently reaches Moonshot through its Anthropic-compatible
        # endpoint, so use the Anthropic SDK's passthrough body for the field.
        return {"extra_body": {"reasoning_effort": normalized}}

    if spec.mode == "mistral_effort":
        # Native Mistral Chat Completions accepts a flat top-level
        # reasoning_effort field. Do not add Mistral to reasoning replay below:
        # there is no catalog-backed flat assistant reasoning field to echo.
        return {"reasoning_effort": normalized}

    if spec.mode == "kimi_coding_effort":
        # Kimi Coding Plan exposes K3 through its Anthropic-compatible endpoint
        # and accepts Claude's output_config effort shape. Deep thinking is
        # always enabled for K3, so no separate thinking toggle is needed.
        return {"output_config": {"effort": normalized}}

    if spec.mode == "google_thinking_budget":
        return {"thinking_config": {"thinking_budget": spec.budgets[normalized]}}

    if spec.mode == "google_thinking_level":
        return {"thinking_config": {"thinking_level": normalized}}

    if spec.mode == "openai_reasoning_effort":
        # OpenAI-compatible reasoning APIs use a flat reasoning_effort field.
        # Fireworks additionally accepts "none" to disable reasoning.
        return {"reasoning_effort": normalized}

    if spec.mode == "cloudflare_reasoning_effort":
        # Workers AI accepts reasoning_effort "none" on DeepSeek V4 Pro and GLM-5.2
        # yet keeps reasoning; the documented chat-template switch actually disables it.
        if normalized == "none":
            return {"reasoning_effort": "none", "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}
        return {"reasoning_effort": normalized}

    if spec.mode == "openrouter_reasoning":
        # OpenRouter nests reasoning controls in its own request object, which the
        # OpenAI SDK doesn't model, so it travels via extra_body. Disabling has to
        # go through {"enabled": False}: effort "none" is not honored by every
        # upstream, and reasoning-mandatory models reject it outright.
        if normalized == "none":
            return {"extra_body": {"reasoning": {"enabled": False}}}
        return {"extra_body": {"reasoning": {"effort": normalized}}}

    if spec.mode == "vercel_ai_gateway_reasoning":
        if normalized == "none":
            return {"extra_body": {"reasoning": {"enabled": False}}}
        if normalized == "enabled":
            return {"extra_body": {"reasoning": {"enabled": True}}}
        return {"extra_body": {"reasoning": {"effort": normalized}}}

    if spec.mode == "openai_responses_reasoning":
        # The Responses API nests reasoning effort under a "reasoning" object,
        # unlike Chat Completions' flat "reasoning_effort". We request
        # summary="auto" so the backend streams a human-readable reasoning summary
        # for the TUI thinking display. (Codex defaults these models to summary
        # "none" and shows no reasoning text; kolega surfaces it, so we keep it
        # on.) This is independent of reasoning continuity, which is carried by
        # reasoning.encrypted_content (see the ChatGPT provider), not the summary.
        return {"reasoning": {"effort": normalized, "summary": "auto"}}

    if spec.mode == "thinking_toggle":
        # Qwen3-style servers: "thinking" object via extra_body.
        return {"extra_body": {"thinking": {"type": "enabled" if normalized != "none" else "disabled"}}}

    if spec.mode == "anthropic_budget":
        if normalized == "none":
            return {"thinking": {"type": "disabled"}}
        return {"thinking": {"type": "enabled", "budget_tokens": spec.budgets[normalized]}}

    raise ValueError(f"Unknown thinking effort mode '{spec.mode}' for {_provider_value(provider)}/{model_name}.")


# Provider-native assistant-message field for replaying prior reasoning on the
# Chat Completions path. Streaming capture reads delta.reasoning_content /
# delta.reasoning (see OpenAIStreamWrapper); replay must echo back the same field
# the provider emits so the model continues its chain-of-thought across tool-call
# rounds instead of re-deriving it. Providers absent here fall back to the
# visible-text ThinkingBlock.to_openai() placeholder. The field is per provider,
# not per mode: Fireworks and Ollama Cloud share mode "openai_reasoning_effort"
# but use different field names.
_REASONING_REPLAY_FIELDS: Dict[str, str] = {
    # Workers AI's field varies by model (Kimi K2.6+ emit ``reasoning``, older
    # models ``reasoning_content``), so echo whichever one the server emitted.
    "cloudflare_workers_ai": "auto",
    "dashscope": "reasoning_content",
    "fireworks": "reasoning_content",
    "llama": "auto",
    "ollama_cloud": "reasoning",
    # OpenRouter emits reasoning as delta.reasoning and requires it echoed back on
    # assistant tool-call turns whenever reasoning is enabled.
    "openrouter": "reasoning",
    "vercel_ai_gateway": "reasoning",
    # Native Tinker feeds OpenAI dicts into openai_messages_to_tinker(), which
    # turns reasoning_content into a leading ThinkingPart and leaves keep/drop
    # policy to each model's cookbook renderer.
    "tinker": "reasoning_content",
    "together": "reasoning",
    # xAI's Chat Completions endpoint returns and accepts reasoning_content even
    # though its public docs only describe the Responses API (verified live
    # against grok-4.3: streaming emits reasoning_content deltas and replaying it
    # on a multi-turn tool-call request is accepted).
    "xai": "reasoning_content",
    "refuseless": "reasoning_content",
}

# Reasoning modes whose reasoning text is replayable via a flat top-level field.
# Responses/Anthropic/Google modes carry reasoning differently and are excluded.
_REASONING_REPLAY_MODES = frozenset(
    {
        "openai_reasoning_effort",
        "cloudflare_reasoning_effort",
        "openrouter_reasoning",
        "tinker_native_effort",
        "vercel_ai_gateway_reasoning",
    }
)


def reasoning_replay_field(provider: str, model_name: str) -> Optional[str]:
    """Return the assistant-message field for replaying prior reasoning, if any.

    Returns the provider-native field name (e.g. ``"reasoning_content"``) only
    when ``model_name`` is a Chat-Completions reasoning model for ``provider`` and
    that provider has a configured replay field. Returns ``None`` for
    non-reasoning models, unknown provider/model pairs, and providers whose
    reasoning is not replayable via a flat field.
    """
    # Spec-declared replay (custom endpoints) takes precedence over the provider map.
    try:
        specs = get_model_specs(provider, model_name)
    except ValueError:
        specs = None
    if specs and specs.get("reasoning_replay") is not None:
        if not prior_reasoning_is_replayable(provider, model_name):
            return None
        value = str(specs["reasoning_replay"])
        return None if value == "off" else value

    provider_key = _provider_value(provider)
    field = _REASONING_REPLAY_FIELDS.get(provider_key)
    if field is None:
        return None
    # A model whose reasoning cannot survive the round trip (an Anthropic model
    # behind a gateway loses its thinking signature) must not replay at all.
    if not prior_reasoning_is_replayable(provider, model_name):
        return None
    try:
        spec = get_thinking_effort_spec(provider, model_name)
    except ValueError:
        # Local llama servers accept arbitrary uncatalogued model ids.
        return field if provider_key == "llama" else None
    # A declared spec gates on its mode; spec-less models may reason by default.
    if spec is not None and spec.mode not in _REASONING_REPLAY_MODES:
        return None
    return field
