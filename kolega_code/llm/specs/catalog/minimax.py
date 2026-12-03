"""MiniMax: first-party Anthropic-compatible endpoint (``api.minimax.io/anthropic``).

``GET /v1/models`` publishes ids and dates only, so the numbers here were probed
live against the endpoint rather than read from a catalog. The listing is not
retirement-aware: it still advertises the M2.x family (M2 through M2.7 and the
``-highspeed`` variants), whose every id has answered 404 "no longer available"
since probed 2026-12-03, so they are not catalogued.

- M3 / M3.1-Flash: 1M *input* window with an independent 524288 output allowance.
- Thinking: M3.1-Flash accepts adaptive effort only (disabling it 400s); M3 emits
  no control, so it exposes none.
"""

from kolega_code.llm.specs.types import ThinkingEffortSpec

MINIMAX_SPECS = {
    # Flagship Flash tier, GA 2026-10-19.
    ("minimax", "MiniMax-M3.1-Flash"): {
        "context_length": 1048576,
        "max_completion_tokens": 524288,
        "input_budget": "separate_output_limit",
        "default_temperature": 1.0,
        "supports_vision": True,
        "thinking_effort": ThinkingEffortSpec(
            options=("low", "medium", "high", "xhigh", "max"),
            default="max",
            mode="anthropic_adaptive_effort",
        ),
        "pricing": {
            "schema_version": 1,
            "pricing_id": "minimax:MiniMax-M3.1-Flash:2026-11-01",
            "provider": "minimax",
            "model": "MiniMax-M3.1-Flash",
            "status": "priced",
            "billing_mode": "pay_as_you_go",
            "currency": "USD",
            "unit": "per_million_tokens",
            "rates": {"input": "0.15", "output": "0.60", "cache_read": "0.015"},
            "checked_at": "2026-11-01",
            "sources": [
                {
                    "url": "https://platform.minimax.io/docs/guides/pricing-paygo",
                    "model_id": "MiniMax-M3.1-Flash",
                    "checked_at": "2026-11-01",
                }
            ],
            "conditions": {},
            "schedules": [],
            "exclusions": ["Taxes, account credits/free allowances, and negotiated discounts."],
        },
    },
    # Same budget as Flash, but reasoning is not surfaced.
    ("minimax", "MiniMax-M3"): {
        "context_length": 1048576,
        "max_completion_tokens": 524288,
        "input_budget": "separate_output_limit",
        "default_temperature": 1.0,
        "supports_vision": True,
        "pricing": {
            "schema_version": 1,
            "pricing_id": "minimax:MiniMax-M3:2026-11-01",
            "provider": "minimax",
            "model": "MiniMax-M3",
            "status": "priced",
            "billing_mode": "pay_as_you_go",
            "currency": "USD",
            "unit": "per_million_tokens",
            "rates": {"input": "0.30", "output": "1.20", "cache_read": "0.06"},
            "checked_at": "2026-11-01",
            "sources": [
                {
                    "url": "https://platform.minimax.io/docs/guides/pricing-paygo",
                    "model_id": "MiniMax-M3",
                    "checked_at": "2026-11-01",
                },
                {
                    "url": "https://platform.minimax.io/docs/api-reference/text-anthropic-api",
                    "model_id": "MiniMax-M3",
                    "checked_at": "2026-11-01",
                },
            ],
            "conditions": {},
            "schedules": [
                {
                    "id": "standard_up_to_512k",
                    "when": {"service_tier": "standard", "max_input_tokens": 512000},
                    "rates": {"input": "0.30", "output": "1.20", "cache_read": "0.06"},
                },
                {
                    "id": "standard_above_512k",
                    "when": {"service_tier": "standard", "min_input_tokens": 512001},
                    "rates": {"input": "0.60", "output": "2.40", "cache_read": "0.12"},
                },
                {
                    "id": "priority_up_to_512k",
                    "when": {"service_tier": "priority", "max_input_tokens": 512000},
                    "rates": {"input": "0.45", "output": "1.80", "cache_read": "0.09"},
                },
                {
                    "id": "priority_above_512k",
                    "when": {"service_tier": "priority", "min_input_tokens": 512001},
                    "rates": {"input": "0.90", "output": "3.60", "cache_read": "0.18"},
                },
            ],
            "exclusions": ["Taxes, account credits/free allowances, and negotiated discounts."],
            "promotion": {"description": "Permanent 50% reduction, as stated in the rate card."},
            "requires_schedule": True,
            "default_context": {"service_tier": "standard"},
            "assumptions": ["512k billing boundary is interpreted as 512,000 input tokens; default tier is Standard."],
        },
    },
}
