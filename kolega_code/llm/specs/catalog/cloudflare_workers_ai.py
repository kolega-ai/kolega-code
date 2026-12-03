from kolega_code.llm.specs.types import ThinkingEffortSpec

# Cloudflare Workers AI (account-scoped OpenAI-compatible Chat Completions).
# Windows, vision flags, and effort ladders/defaults come from Cloudflare's model
# metadata (``/ai/models/search``); Workers AI publishes no output ceilings, so
# caps are Kolega's own reservation inside a shared window. Only tool-calling
# models with at least a 128K window are curated; ``models refresh`` discovers
# the rest.
CLOUDFLARE_WORKERS_AI_SPECS = {
    ("cloudflare_workers_ai", "@cf/zai-org/glm-5.3"): {
        "context_length": 1048576,
        "max_completion_tokens": 131072,
        "input_budget": "window_minus_output",
        "default_temperature": 0.6,
        "supports_vision": False,
        "thinking_effort": ThinkingEffortSpec(
            options=("low", "high", "max"),
            default="max",
            mode="cloudflare_reasoning_effort",
        ),
        "pricing": {
            "schema_version": 1,
            "pricing_id": "cloudflare_workers_ai:@cf/zai-org/glm-5.3:2026-11-01",
            "provider": "cloudflare_workers_ai",
            "model": "@cf/zai-org/glm-5.3",
            "status": "priced",
            "billing_mode": "workers_ai_neuron_equivalent_usd",
            "currency": "USD",
            "unit": "per_million_tokens",
            "rates": {"input": "1.400", "output": "4.400", "cache_read": "0.260"},
            "checked_at": "2026-11-01",
            "sources": [
                {
                    "url": "https://developers.cloudflare.com/workers-ai/platform/pricing/",
                    "model_id": "@cf/zai-org/glm-5.3",
                    "checked_at": "2026-11-01",
                }
            ],
            "conditions": {},
            "schedules": [],
            "exclusions": ["Taxes, account credits/free allowances, and negotiated discounts."],
            "neuron_conversion": {"usd_per_1000_neurons": "0.011"},
            "cache_policy": {"cache_write": "included", "cache_read": "separate"},
            "assumptions": [
                "Published equivalent USD list value; neuron rounding may differ at billing precision.",
                "10,000 free neurons per day are account-wide and reset at 00:00 UTC; no per-session quota allocation.",
                "No DeepSeek-native or other upstream-vendor time discount applies to this Cloudflare route.",
            ],
        },
    },
    ("cloudflare_workers_ai", "@cf/deepseek-ai/deepseek-v4.1-flash-1017"): {
        "context_length": 1048576,
        "max_completion_tokens": 65536,
        "input_budget": "window_minus_output",
        "default_temperature": 1.0,
        "supports_vision": True,
        "thinking_effort": ThinkingEffortSpec(
            options=("none", "low", "high", "max"),
            default="high",
            mode="cloudflare_reasoning_effort",
        ),
        "pricing": {
            "schema_version": 1,
            "pricing_id": "cloudflare_workers_ai:@cf/deepseek-ai/deepseek-v4.1-flash-1017:2026-11-01",
            "provider": "cloudflare_workers_ai",
            "model": "@cf/deepseek-ai/deepseek-v4.1-flash-1017",
            "status": "priced",
            "billing_mode": "workers_ai_neuron_equivalent_usd",
            "currency": "USD",
            "unit": "per_million_tokens",
            "rates": {"input": "0.300", "output": "1.200", "cache_read": "0.006"},
            "checked_at": "2026-11-01",
            "sources": [
                {
                    "url": "https://developers.cloudflare.com/workers-ai/platform/pricing/",
                    "model_id": "@cf/deepseek-ai/deepseek-v4.1-flash-1017",
                    "checked_at": "2026-11-01",
                }
            ],
            "conditions": {},
            "schedules": [],
            "exclusions": ["Taxes, account credits/free allowances, and negotiated discounts."],
            "neuron_conversion": {"usd_per_1000_neurons": "0.011"},
            "cache_policy": {"cache_write": "included", "cache_read": "separate"},
            "assumptions": [
                "Published equivalent USD list value; neuron rounding may differ at billing precision.",
                "10,000 free neurons per day are account-wide and reset at 00:00 UTC; no per-session quota allocation.",
                "No DeepSeek-native or other upstream-vendor time discount applies to this Cloudflare route.",
            ],
        },
    },
    ("cloudflare_workers_ai", "@cf/qwen/qwen3.8-27b"): {
        "context_length": 262144,
        "max_completion_tokens": 32768,
        "input_budget": "window_minus_output",
        "default_temperature": 0.6,
        "supports_vision": True,
        "thinking_effort": ThinkingEffortSpec(
            options=("low", "medium", "xhigh"),
            default="xhigh",
            mode="cloudflare_reasoning_effort",
        ),
        "pricing": {
            "schema_version": 1,
            "pricing_id": "cloudflare_workers_ai:@cf/qwen/qwen3.8-27b:2026-11-01",
            "provider": "cloudflare_workers_ai",
            "model": "@cf/qwen/qwen3.8-27b",
            "status": "priced",
            "billing_mode": "workers_ai_neuron_equivalent_usd",
            "currency": "USD",
            "unit": "per_million_tokens",
            "rates": {"input": "0.450", "output": "3.200"},
            "checked_at": "2026-11-01",
            "sources": [
                {
                    "url": "https://developers.cloudflare.com/workers-ai/platform/pricing/",
                    "model_id": "@cf/qwen/qwen3.8-27b",
                    "checked_at": "2026-11-01",
                }
            ],
            "conditions": {},
            "schedules": [],
            "exclusions": ["Taxes, account credits/free allowances, and negotiated discounts."],
            "neuron_conversion": {"usd_per_1000_neurons": "0.011"},
            "cache_policy": {"cache_write": "included", "cache_read": "included"},
            "assumptions": [
                "Published equivalent USD list value; neuron rounding may differ at billing precision.",
                "10,000 free neurons per day are account-wide and reset at 00:00 UTC; no per-session quota allocation.",
                "No DeepSeek-native or other upstream-vendor time discount applies to this Cloudflare route.",
            ],
        },
    },
    ("cloudflare_workers_ai", "@cf/google/gemma-4-26b-a4b-it"): {
        "context_length": 256000,
        "max_completion_tokens": 32768,
        "input_budget": "window_minus_output",
        "default_temperature": 1.0,
        "supports_vision": True,
        # Replayed reasoning makes it answer inside reasoning_content with empty content
        # after a tool result (probed 2026-10-26: 3/5 replayed vs 5/5 dropped).
        "drop_prior_reasoning": True,
        "pricing": {
            "schema_version": 1,
            "pricing_id": "cloudflare_workers_ai:@cf/google/gemma-4-26b-a4b-it:2026-11-01",
            "provider": "cloudflare_workers_ai",
            "model": "@cf/google/gemma-4-26b-a4b-it",
            "status": "priced",
            "billing_mode": "workers_ai_neuron_equivalent_usd",
            "currency": "USD",
            "unit": "per_million_tokens",
            "rates": {"input": "0.100", "output": "0.300"},
            "checked_at": "2026-11-01",
            "sources": [
                {
                    "url": "https://developers.cloudflare.com/workers-ai/platform/pricing/",
                    "model_id": "@cf/google/gemma-4-26b-a4b-it",
                    "checked_at": "2026-11-01",
                }
            ],
            "conditions": {},
            "schedules": [],
            "exclusions": ["Taxes, account credits/free allowances, and negotiated discounts."],
            "neuron_conversion": {"usd_per_1000_neurons": "0.011"},
            "cache_policy": {"cache_write": "included", "cache_read": "included"},
            "assumptions": [
                "Published equivalent USD list value; neuron rounding may differ at billing precision.",
                "10,000 free neurons per day are account-wide and reset at 00:00 UTC; no per-session quota allocation.",
                "No DeepSeek-native or other upstream-vendor time discount applies to this Cloudflare route.",
            ],
        },
    },
    ("cloudflare_workers_ai", "@cf/openai/gpt-oss-120b"): {
        "context_length": 128000,
        "max_completion_tokens": 32768,
        "input_budget": "window_minus_output",
        "default_temperature": 1.0,
        "supports_vision": False,
        "preferred_edit_protocol": "codex_apply_patch",
        "thinking_effort": ThinkingEffortSpec(
            options=("low", "medium", "high"),
            default="medium",
            mode="cloudflare_reasoning_effort",
        ),
        "pricing": {
            "schema_version": 1,
            "pricing_id": "cloudflare_workers_ai:@cf/openai/gpt-oss-120b:2026-11-01",
            "provider": "cloudflare_workers_ai",
            "model": "@cf/openai/gpt-oss-120b",
            "status": "priced",
            "billing_mode": "workers_ai_neuron_equivalent_usd",
            "currency": "USD",
            "unit": "per_million_tokens",
            "rates": {"input": "0.350", "output": "0.750"},
            "checked_at": "2026-11-01",
            "sources": [
                {
                    "url": "https://developers.cloudflare.com/workers-ai/platform/pricing/",
                    "model_id": "@cf/openai/gpt-oss-120b",
                    "checked_at": "2026-11-01",
                }
            ],
            "conditions": {},
            "schedules": [],
            "exclusions": ["Taxes, account credits/free allowances, and negotiated discounts."],
            "neuron_conversion": {"usd_per_1000_neurons": "0.011"},
            "cache_policy": {"cache_write": "included", "cache_read": "included"},
            "assumptions": [
                "Published equivalent USD list value; neuron rounding may differ at billing precision.",
                "10,000 free neurons per day are account-wide and reset at 00:00 UTC; no per-session quota allocation.",
                "No DeepSeek-native or other upstream-vendor time discount applies to this Cloudflare route.",
            ],
        },
    },
    ("cloudflare_workers_ai", "@cf/openai/gpt-oss-20b"): {
        "context_length": 128000,
        "max_completion_tokens": 32768,
        "input_budget": "window_minus_output",
        "default_temperature": 1.0,
        "supports_vision": False,
        "preferred_edit_protocol": "codex_apply_patch",
        "thinking_effort": ThinkingEffortSpec(
            options=("low", "medium", "high"),
            default="medium",
            mode="cloudflare_reasoning_effort",
        ),
        "pricing": {
            "schema_version": 1,
            "pricing_id": "cloudflare_workers_ai:@cf/openai/gpt-oss-20b:2026-11-01",
            "provider": "cloudflare_workers_ai",
            "model": "@cf/openai/gpt-oss-20b",
            "status": "priced",
            "billing_mode": "workers_ai_neuron_equivalent_usd",
            "currency": "USD",
            "unit": "per_million_tokens",
            "rates": {"input": "0.200", "output": "0.300"},
            "checked_at": "2026-11-01",
            "sources": [
                {
                    "url": "https://developers.cloudflare.com/workers-ai/platform/pricing/",
                    "model_id": "@cf/openai/gpt-oss-20b",
                    "checked_at": "2026-11-01",
                }
            ],
            "conditions": {},
            "schedules": [],
            "exclusions": ["Taxes, account credits/free allowances, and negotiated discounts."],
            "neuron_conversion": {"usd_per_1000_neurons": "0.011"},
            "cache_policy": {"cache_write": "included", "cache_read": "included"},
            "assumptions": [
                "Published equivalent USD list value; neuron rounding may differ at billing precision.",
                "10,000 free neurons per day are account-wide and reset at 00:00 UTC; no per-session quota allocation.",
                "No DeepSeek-native or other upstream-vendor time discount applies to this Cloudflare route.",
            ],
        },
    },
    ("cloudflare_workers_ai", "@cf/zai-org/glm-4.7-flash"): {
        "context_length": 131072,
        "max_completion_tokens": 16384,
        "input_budget": "window_minus_output",
        "default_temperature": 0.6,
        "supports_vision": False,
        "pricing": {
            "schema_version": 1,
            "pricing_id": "cloudflare_workers_ai:@cf/zai-org/glm-4.7-flash:2026-11-01",
            "provider": "cloudflare_workers_ai",
            "model": "@cf/zai-org/glm-4.7-flash",
            "status": "priced",
            "billing_mode": "workers_ai_neuron_equivalent_usd",
            "currency": "USD",
            "unit": "per_million_tokens",
            "rates": {"input": "0.060", "output": "0.400"},
            "checked_at": "2026-11-01",
            "sources": [
                {
                    "url": "https://developers.cloudflare.com/workers-ai/platform/pricing/",
                    "model_id": "@cf/zai-org/glm-4.7-flash",
                    "checked_at": "2026-11-01",
                }
            ],
            "conditions": {},
            "schedules": [],
            "exclusions": ["Taxes, account credits/free allowances, and negotiated discounts."],
            "neuron_conversion": {"usd_per_1000_neurons": "0.011"},
            "cache_policy": {"cache_write": "included", "cache_read": "included"},
            "assumptions": [
                "Published equivalent USD list value; neuron rounding may differ at billing precision.",
                "10,000 free neurons per day are account-wide and reset at 00:00 UTC; no per-session quota allocation.",
                "No DeepSeek-native or other upstream-vendor time discount applies to this Cloudflare route.",
            ],
        },
    },
    ("cloudflare_workers_ai", "@cf/thinkingmachines/inkling-2-small"): {
        "context_length": 1048576,
        "max_completion_tokens": 131072,
        "input_budget": "window_minus_output",
        "default_temperature": 1.0,
        "supports_vision": True,
        "thinking_effort": ThinkingEffortSpec(
            options=("none", "minimal", "low", "medium", "high", "max"),
            default="high",
            mode="cloudflare_reasoning_effort",
        ),
        "pricing": {
            "schema_version": 1,
            "pricing_id": "cloudflare_workers_ai:@cf/thinkingmachines/inkling-2-small:2026-12-03",
            "provider": "cloudflare_workers_ai",
            "model": "@cf/thinkingmachines/inkling-2-small",
            "status": "priced",
            "billing_mode": "workers_ai_neuron_equivalent_usd",
            "currency": "USD",
            "unit": "per_million_tokens",
            "rates": {"input": "0.300", "output": "1.000", "cache_read": "0.100"},
            "checked_at": "2026-12-03",
            "sources": [
                {
                    "url": "https://developers.cloudflare.com/workers-ai/platform/pricing/",
                    "model_id": "@cf/thinkingmachines/inkling-2-small",
                    "checked_at": "2026-12-03",
                }
            ],
            "conditions": {},
            "schedules": [],
            "exclusions": ["Taxes, account credits/free allowances, and negotiated discounts."],
            "neuron_conversion": {"usd_per_1000_neurons": "0.011"},
            "cache_policy": {"cache_write": "included", "cache_read": "separate"},
            "assumptions": [
                "Published equivalent USD list value; neuron rounding may differ at billing precision.",
                "10,000 free neurons per day are account-wide and reset at 00:00 UTC; no per-session quota allocation.",
                "No DeepSeek-native or other upstream-vendor time discount applies to this Cloudflare route.",
            ],
        },
    },
}
