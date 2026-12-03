from typing import Any, Dict, Tuple

from .anthropic import ANTHROPIC_SPECS
from .mistral import MISTRAL_SPECS
from .moonshot import MOONSHOT_SPECS
from .kimi_coding import KIMI_CODING_SPECS
from .minimax import MINIMAX_SPECS
from .deepseek import DEEPSEEK_SPECS
from .openai import OPENAI_SPECS
from .openai_chatgpt import OPENAI_CHATGPT_SPECS
from .together import TOGETHER_SPECS
from .google import GOOGLE_SPECS
from .xai import XAI_SPECS
from .groq import GROQ_SPECS
from .ollama_cloud import OLLAMA_CLOUD_SPECS
from .fireworks import FIREWORKS_SPECS
from .dashscope import DASHSCOPE_SPECS
from .zai import ZAI_SPECS
from .thinking_machines import THINKING_MACHINES_SPECS
from .tinker import TINKER_SPECS, TINKER_WILDCARD_SPECS
from .perplexity_agent import PERPLEXITY_AGENT_SPECS
from .cloudflare_workers_ai import CLOUDFLARE_WORKERS_AI_SPECS
from .openrouter import OPENROUTER_SPECS
from .vercel_ai_gateway import VERCEL_AI_GATEWAY_SPECS
from .refuseless import REFUSELESS_SPECS
from .bedrock import BEDROCK_SPECS

# Dictionary mapping (provider, model_name) to model specifications.
# Each entry contains context_length (maximum input tokens), max_completion_tokens,
# default_temperature, and optional model capability flags.
#
# ``supports_vision`` indicates whether a model accepts image input. When
# uncertain, default to False (the safe failure mode is a clear "model doesn't
# support images" message rather than a mid-conversation API error). The flag
# is the single tunable knob and is consumed by ``supports_vision()`` below,
# ``BaseAgent._unsupported_attachment_message`` (replacing the old hardcoded
# DeepSeek guard), and the ``read_image`` tool gate.
MODEL_SPECS: Dict[Tuple[str, str], Dict[str, Any]] = {
    **ANTHROPIC_SPECS,
    **MISTRAL_SPECS,
    **MOONSHOT_SPECS,
    **KIMI_CODING_SPECS,
    **MINIMAX_SPECS,
    **DEEPSEEK_SPECS,
    **OPENAI_SPECS,
    **OPENAI_CHATGPT_SPECS,
    **TOGETHER_SPECS,
    **GOOGLE_SPECS,
    **XAI_SPECS,
    **GROQ_SPECS,
    **OLLAMA_CLOUD_SPECS,
    **FIREWORKS_SPECS,
    **DASHSCOPE_SPECS,
    **ZAI_SPECS,
    **THINKING_MACHINES_SPECS,
    **TINKER_SPECS,
    # Generated Perplexity Agent API catalog; see specs/perplexity_catalog.py.
    **PERPLEXITY_AGENT_SPECS,
    **CLOUDFLARE_WORKERS_AI_SPECS,
    **REFUSELESS_SPECS,
    # The OpenRouter gateway catalog is generated and merged last so it can
    # never shadow a hand-maintained direct-provider entry. Its insertion order
    # is OpenRouter's own usage ranking, and its leading entries carry
    # ``featured`` so pickers stay short.
    **OPENROUTER_SPECS,
    **VERCEL_AI_GATEWAY_SPECS,
    # Generated from AWS's API compatibility table; see specs/bedrock_catalog.py.
    **BEDROCK_SPECS,
}

# Wildcard spec templates: fallback specs for uncatalogued, per-user model
# identifiers (Tinker sampler checkpoint paths), resolved by prefix. Consulted
# by ``get_model_specs`` after exact entries and by the config/UI validation
# helpers (``model_is_known``, ``provider_has_wildcard_models``).
WILDCARD_MODEL_SPECS: Dict[Tuple[str, str], Dict[str, Any]] = {
    **TINKER_WILDCARD_SPECS,
}
