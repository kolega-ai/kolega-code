"""Shared token-level trace record for RL trajectory capture.

A dependency-free leaf module so extension authors can import ``TokenTraceRecord``
from ``kolega_code`` without loading optional provider SDKs (OpenAI, Tinker/torch).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class TokenTraceRecord:
    """Structured token-level record of one LLM call, for on-policy RL."""

    model: str
    base_model: str
    request_role: Optional[Dict[str, Any]]
    prompt_tokens: List[int]
    sampled_tokens: List[int]
    sampled_text: str
    logprobs: List[Optional[float]]
    stop_reason: str
    termination: str
    cache_hit_tokens: int
    temperature: Optional[float]
    max_tokens: Optional[int]
    provider: str = ""
