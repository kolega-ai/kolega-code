"""Persistent CLI settings for provider/model selection and API keys."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from filelock import FileLock
from filelock import Timeout as FileLockTimeout

from kolega_code.local_state import write_private_text
from kolega_code.llm.specs.custom_endpoints import (
    API_STYLES,
    CUSTOM_THINKING_MODES,
    REASONING_REPLAY_VALUES,
    valid_custom_endpoint_id,
)
from kolega_code.permissions import PermissionMode

from .session_store import default_state_dir

SETTINGS_SCHEMA_VERSION = 3
_SUPPORTED_SCHEMA_VERSIONS = {1, 2, 3}
# Keys read from each saved per-agent-role model entry. Operational model-slot
# entries carry only provider/model; the filter below drops what is absent.
_AGENT_MODEL_KEYS = ("provider", "model", "thinking_effort")
# Operational model slots that can be pinned independently of the active model.
MODEL_SLOTS = ("fast",)
# Reserved keys in the shared ``api_keys`` dict used for cloud web-search backends.
WEB_SEARCH_KEY_NAMES = ("firecrawl", "tavily")


class SettingsStoreError(RuntimeError):
    """Raised when CLI settings cannot be loaded or saved."""


SETTINGS_LOCK_TIMEOUT_SECONDS = 10.0
_MCP_PROJECT_MAP_KEYS = {"mcp_local_servers", "mcp_project_server_overrides"}


def _as_mapping(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _merge_mcp_project_maps(base: object, current: object, on_disk: object) -> dict[str, Any]:
    original = _as_mapping(base)
    modified = _as_mapping(current)
    merged = _as_mapping(on_disk).copy()
    for project in original.keys() | modified.keys():
        before = _as_mapping(original.get(project))
        after = _as_mapping(modified.get(project))
        if before == after:
            continue
        entries = _as_mapping(merged.get(project)).copy()
        for server_id in before.keys() - after.keys():
            entries.pop(server_id, None)
        # A server definition is indivisible, even when both writers changed different fields.
        entries.update({server_id: entry for server_id, entry in after.items() if before.get(server_id) != entry})
        if entries:
            merged[project] = entries
        else:
            merged.pop(project, None)
    return merged


def _merge_settings_documents(
    base: dict[str, Any],
    current: dict[str, Any],
    on_disk: dict[str, Any],
    *,
    top_level: bool = True,
) -> dict[str, Any]:
    """Apply one writer's changes on top of the current document.

    ``base`` is the state the writer loaded, so keys it did not touch keep the
    on-disk value and a stale writer cannot revert another process's change.
    Nested dicts merge key by key, and keys the writer never saw survive.
    """
    merged: dict[str, Any] = {}
    for key in set(base) | set(current) | set(on_disk):
        if top_level and key in _MCP_PROJECT_MAP_KEYS:
            merged[key] = _merge_mcp_project_maps(base.get(key), current.get(key), on_disk.get(key))
            continue
        if key not in current:
            if key in base:
                continue
            if key in on_disk:
                merged[key] = on_disk[key]
            continue
        if key in base and base[key] == current[key]:
            merged[key] = on_disk[key] if key in on_disk else current[key]
            continue
        if key not in base and current[key] is None and key in on_disk:
            merged[key] = on_disk[key]
            continue
        if isinstance(base.get(key), dict) and isinstance(current[key], dict) and isinstance(on_disk.get(key), dict):
            merged[key] = _merge_settings_documents(base[key], current[key], on_disk[key], top_level=False)
            continue
        if key not in base and isinstance(current[key], dict) and isinstance(on_disk.get(key), dict):
            merged[key] = _merge_settings_documents({}, current[key], on_disk[key], top_level=False)
            continue
        merged[key] = current[key]
    return merged


def _coerce_model_entries(raw: object) -> dict[str, dict]:
    """Normalize a stored key -> {provider, model, ...} mapping.

    Shared by ``agent_models`` (keyed by agent role) and ``model_slots`` (keyed by
    operational slot). Tolerant of partial/legacy data: entries without a provider
    or model are dropped so a malformed file can never crash startup."""
    if not isinstance(raw, dict):
        return {}
    result: dict[str, dict] = {}
    for role, entry in raw.items():
        if not isinstance(entry, dict):
            continue
        provider = entry.get("provider")
        model = entry.get("model")
        if not provider or not model:
            continue
        normalized = {key: entry[key] for key in _AGENT_MODEL_KEYS if entry.get(key) is not None}
        result[str(role)] = normalized
    return result


def _coerce_oauth_tokens(raw: object) -> dict[str, dict]:
    """Normalize a stored oauth_tokens mapping (provider -> token dict).

    Tolerant of partial/legacy data: an entry missing the access/refresh token
    is dropped so a malformed file can never crash startup."""
    if not isinstance(raw, dict):
        return {}
    result: dict[str, dict] = {}
    for provider, entry in raw.items():
        if not isinstance(entry, dict):
            continue
        if not entry.get("access_token") or not entry.get("refresh_token"):
            continue
        result[str(provider)] = dict(entry)
    return result


def _coerce_permission_mode(raw: object) -> str:
    """Normalize a stored permission mode, falling back safely for old/bad files."""
    if raw is None:
        return PermissionMode.ASK.value
    try:
        return PermissionMode(str(raw).lower()).value
    except ValueError:
        return PermissionMode.ASK.value


def _coerce_local_mcp_servers(raw: object) -> dict[str, dict[str, dict[str, Any]]]:
    """Normalize ``mcp_local_servers`` (project path -> server id -> server entry).

    Structural only: an entry that is not an object is dropped so a malformed file
    can never crash startup. Whether an entry is a valid server is checked when the
    project's MCP configuration is loaded, and reported there as a diagnostic.
    """
    if not isinstance(raw, dict):
        return {}
    projects: dict[str, dict[str, dict[str, Any]]] = {}
    for project, servers in raw.items():
        if not isinstance(servers, dict):
            continue
        entries = {str(server_id): dict(entry) for server_id, entry in servers.items() if isinstance(entry, dict)}
        if entries:
            projects[str(project)] = entries
    return projects


def _coerce_mcp_server_overrides(raw: object) -> dict[str, dict[str, bool]]:
    """Normalize ``mcp_project_server_overrides`` (project path -> server id -> enabled)."""
    if not isinstance(raw, dict):
        return {}
    projects: dict[str, dict[str, bool]] = {}
    for project, overrides in raw.items():
        if not isinstance(overrides, dict):
            continue
        entries = {str(server_id): enabled for server_id, enabled in overrides.items() if isinstance(enabled, bool)}
        if entries:
            projects[str(project)] = entries
    return projects


def _coerce_optional_bool(raw: object) -> Optional[bool]:
    """Normalize an optional stored boolean; anything else becomes None."""
    return raw if isinstance(raw, bool) else None


def _coerce_optional_text(raw: object) -> Optional[str]:
    """Normalize an optional stored string; blank becomes None."""
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return None


def _coerce_custom_endpoints(raw: object) -> dict[str, dict]:
    """Normalize a stored endpoint-id -> endpoint-definition mapping.

    Tolerant of hand-edits: entries with an invalid id, api_style, or base_url are
    dropped; invalid numerics are dropped so defaults apply; an invalid thinking
    block or reasoning_replay value is dropped/coerced. A malformed file can never
    crash startup."""
    if not isinstance(raw, dict):
        return {}
    result: dict[str, dict] = {}
    for endpoint_id, entry in raw.items():
        if not isinstance(endpoint_id, str) or not valid_custom_endpoint_id(endpoint_id):
            continue
        if not isinstance(entry, dict):
            continue
        if entry.get("api_style") not in API_STYLES:
            continue
        base_url = entry.get("base_url")
        if not isinstance(base_url, str) or not base_url.strip():
            continue
        cleaned: dict[str, Any] = {key: value for key, value in entry.items() if value is not None and key != "models"}
        for key in ("context_length", "max_output_tokens"):
            value = cleaned.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                cleaned.pop(key, None)
        temperature = cleaned.get("temperature")
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not (0 < float(temperature) <= 2)
        ):
            cleaned.pop("temperature", None)
        thinking = cleaned.get("thinking")
        if not isinstance(thinking, dict) or thinking.get("mode") not in CUSTOM_THINKING_MODES:
            cleaned.pop("thinking", None)
        replay = cleaned.get("reasoning_replay")
        if replay not in REASONING_REPLAY_VALUES:
            cleaned["reasoning_replay"] = "auto"
        if "trace_logprobs" in cleaned and not isinstance(cleaned["trace_logprobs"], bool):
            cleaned.pop("trace_logprobs", None)
        if "trace_extra_body" in cleaned and not isinstance(cleaned["trace_extra_body"], dict):
            cleaned.pop("trace_extra_body", None)
        models = entry.get("models")
        if isinstance(models, dict):
            cleaned["models"] = {
                str(name): dict(spec)
                for name, spec in models.items()
                if isinstance(name, str) and isinstance(spec, dict)
            }
        result[endpoint_id] = cleaned
    return result


# Valid range (inclusive) for the user-facing compression threshold, in percent.
COMPRESSION_THRESHOLD_MIN_PERCENT = 10
COMPRESSION_THRESHOLD_MAX_PERCENT = 100


def _coerce_compression_threshold(raw: object) -> Optional[float]:
    """Normalize a stored compression-threshold percent, dropping invalid values.

    Tolerant of hand-edits: anything that is not a number in the valid range
    becomes None (the built-in default) instead of failing startup. Note bool is
    a subclass of int, so it must be rejected explicitly."""
    if raw is None or isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    value = float(raw)
    if COMPRESSION_THRESHOLD_MIN_PERCENT <= value <= COMPRESSION_THRESHOLD_MAX_PERCENT:
        return value
    return None


def _coerce_gateway(raw: object) -> dict[str, Any]:
    """Normalize the stored ``gateway`` settings section.

    Access restrictions are validated before any tolerant coercion. Other
    invalid/unknown knobs may still fall back to the gateway's defaults.
    """
    # Local import avoids gateway.__init__ -> config -> settings at import time.
    from kolega_code.gateway.access_settings import AccessSettingsError, validate_access_settings

    try:
        raw = validate_access_settings(raw)
    except AccessSettingsError as exc:
        raise SettingsStoreError(str(exc)) from exc
    result: dict[str, Any] = {}
    for key, value in raw.items():
        key = str(key)
        if key in ("allowed_users", "group_ids", "pairing_enabled"):
            result[key] = value  # Already validated; never discard a restriction.
        elif key == "session_idle_ttl_seconds":
            if value is None or (isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0):
                result[key] = value
        elif key in ("pairing_code_ttl_seconds", "request_timeout_seconds", "edit_throttle_seconds"):
            if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
                result[key] = float(value)
        elif key == "max_sessions":
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                result[key] = value
        elif key in ("adapter", "project", "permission_mode", "telegram_proxy"):
            if isinstance(value, str) and value.strip():
                result[key] = value.strip()
    return result


@dataclass
class CliSettings:
    active_provider: Optional[str] = None
    active_model: Optional[str] = None
    active_thinking_effort: Optional[str] = None
    active_theme: Optional[str] = None
    # Opt-in local tips on fresh TUI sessions. Missing/invalid values stay off.
    discovery_tips: bool = False
    api_keys: dict[str, str] = field(default_factory=dict)
    # Per-agent-role model overrides, keyed by AgentRole value (e.g. "investigation"),
    # each value a {provider, model, thinking_effort} dict. Empty = every role uses
    # the active model.
    agent_models: dict[str, dict] = field(default_factory=dict)
    # Operational model-slot overrides, keyed by MODEL_SLOTS value ("fast"),
    # each a {provider, model} dict. Empty = the slot inherits the
    # active model. Additive optional field — absent in older files -> empty
    # mapping, no schema bump (same convention as web_search_backend).
    model_slots: dict[str, dict] = field(default_factory=dict)
    # Resolved project paths whose .kolega/hooks.json the user has opted to trust.
    trusted_hook_projects: list[str] = field(default_factory=list)
    # Resolved project paths whose MCP servers (.mcp.json or .kolega/mcp_servers.json)
    # the user has opted to trust.
    trusted_mcp_projects: list[str] = field(default_factory=list)
    # Resolved project paths whose .kolega/lsp.json the user has opted to trust.
    trusted_lsp_projects: list[str] = field(default_factory=list)
    # `local` scope MCP servers, keyed by resolved project path and then server id.
    # Additive optional field — absent in older files -> empty mapping, no schema bump.
    mcp_local_servers: dict[str, dict[str, dict[str, Any]]] = field(default_factory=dict)
    # Private per-project enable/disable choices for project-scope MCP servers, keyed
    # like mcp_local_servers; the shared definition is never edited for these.
    # Additive optional field — absent in older files -> empty mapping, no schema bump.
    mcp_project_server_overrides: dict[str, dict[str, bool]] = field(default_factory=dict)
    # Web search backend selection. Additive optional fields (absent -> None -> the
    # "duckduckgo" default is applied downstream), so no schema bump is needed — same
    # convention as active_theme. Cloud backend API keys live in api_keys under the
    # WEB_SEARCH_KEY_NAMES keys.
    web_search_backend: Optional[str] = None
    web_search_base_url: Optional[str] = None
    # Web tool mode (auto/hosted/client/off). Additive optional — absent ->
    # None -> the "auto" default is applied downstream in cli/config.py.
    web_search_mode: Optional[str] = None
    # ChatGPT-subscription OAuth credentials, keyed by provider value (e.g.
    # "openai_chatgpt"), each a serialized OAuthTokens dict. Additive optional
    # field — absent in older files -> empty mapping, no schema bump (same
    # convention as web_search_backend / active_theme).
    oauth_tokens: dict[str, dict] = field(default_factory=dict)
    # Remote voice transcription. Pluggable providers mirror the web-search
    # backend convention: absent in older files -> None -> defaults applied
    # downstream in kolega_code.gateway.stt ("groq", disabled). Providers
    # reuse their stored LLM API key from api_keys.
    stt_enabled: Optional[bool] = None
    stt_provider: Optional[str] = None
    stt_model: Optional[str] = None
    # The messaging gateway's Telegram bot token (BotFather). Saved by
    # `kolega-code gateway telegram setup`. Additive optional field —
    # absent in older files -> None, no schema bump.
    telegram_bot_token: Optional[str] = None
    # Messaging gateway configuration (adapter, allowlists, pairing, timeouts,
    # STT, proxy). Additive optional section — absent in older files -> empty
    # mapping -> the gateway's built-in defaults apply. See
    # kolega_code.gateway.config for the keys and defaults.
    gateway: dict[str, Any] = field(default_factory=dict)
    # Global default for new TUI sessions. Resumed sessions keep their own
    # SessionRecord.permission_mode unless a CLI override is supplied.
    permission_mode: str = PermissionMode.ASK.value
    # Additive optional field — absent in older files -> None -> use default
    # LSP config (enabled=True).
    lsp_enabled: Optional[bool] = None
    # Additive optional field — absent in older files -> None -> eval tool
    # enabled (persistent code kernels with the loopback tool bridge).
    eval_enabled: Optional[bool] = None
    # Additive optional field — absent in older files -> None -> sub-agent
    # dispatch (dispatch_agent) enabled.
    subagents_enabled: Optional[bool] = None
    # Additive optional field — absent in older files -> None -> Agent Skills
    # enabled.
    skills_enabled: Optional[bool] = None
    # Context-window usage percent that triggers automatic history compression.
    # Additive optional field — absent in older files -> None -> the agent's
    # built-in default (95%).
    compression_threshold: Optional[float] = None
    context_usage_reminders_enabled: Optional[bool] = None
    # Custom model endpoints keyed by endpoint id (provider value "custom:<id>").
    # Additive optional field — absent in older files -> empty mapping.
    custom_endpoints: dict[str, dict] = field(default_factory=dict)
    usage_pricing: dict[str, Any] = field(default_factory=dict)
    # Account that scopes Cloudflare Workers AI requests (not a secret; the API
    # token lives in api_keys). Additive optional field — absent -> None.
    cloudflare_account_id: Optional[str] = None
    # Amazon Bedrock connection facts (not secrets; the API key lives in api_keys
    # and the Identity Center sign-in in oauth_tokens). Additive — absent -> None.
    bedrock_region: Optional[str] = None
    bedrock_sso_start_url: Optional[str] = None
    bedrock_sso_region: Optional[str] = None
    schema_version: int = SETTINGS_SCHEMA_VERSION
    # The document this instance was loaded from, used as the merge base by
    # SettingsStore.save(). Never serialized.
    _merge_base: Optional[dict[str, Any]] = field(default=None, repr=False, compare=False)

    @classmethod
    def from_dict(cls, data: dict) -> "CliSettings":
        schema_version = data.get("schema_version")
        if schema_version not in _SUPPORTED_SCHEMA_VERSIONS:
            raise SettingsStoreError(f"Unsupported settings schema version: {data.get('schema_version')}")
        api_keys = data.get("api_keys") or {}
        trusted = data.get("trusted_hook_projects") or []
        trusted_mcp = data.get("trusted_mcp_projects") or []
        trusted_lsp = data.get("trusted_lsp_projects") or []
        return cls(
            schema_version=SETTINGS_SCHEMA_VERSION,
            active_provider=data.get("active_provider"),
            active_model=data.get("active_model"),
            active_thinking_effort=data.get("active_thinking_effort") if schema_version >= 2 else None,
            # Additive optional field; safe to read from any schema version
            # (absent in older files -> None -> default theme is applied).
            active_theme=data.get("active_theme"),
            discovery_tips=_coerce_optional_bool(data.get("discovery_tips")) is True,
            api_keys={str(provider): str(key) for provider, key in api_keys.items() if key},
            # Additive optional field; absent in pre-v3 files -> empty mapping.
            agent_models=_coerce_model_entries(data.get("agent_models")),
            # Additive optional field; absent in older files -> empty mapping.
            # Legacy "thinking" slot entries (pre-removal) are dropped on load.
            model_slots={
                slot: entry
                for slot, entry in _coerce_model_entries(data.get("model_slots")).items()
                if slot in MODEL_SLOTS
            },
            trusted_hook_projects=[str(path) for path in trusted if path],
            trusted_mcp_projects=[str(path) for path in trusted_mcp if path],
            trusted_lsp_projects=[str(path) for path in trusted_lsp if path],
            # Additive optional fields; absent in older files -> empty mapping.
            mcp_local_servers=_coerce_local_mcp_servers(data.get("mcp_local_servers")),
            mcp_project_server_overrides=_coerce_mcp_server_overrides(data.get("mcp_project_server_overrides")),
            # Additive optional fields; absent in older files -> None -> default backend.
            web_search_backend=data.get("web_search_backend"),
            web_search_base_url=data.get("web_search_base_url"),
            web_search_mode=data.get("web_search_mode"),
            # Additive optional field; absent in older files -> empty mapping.
            oauth_tokens=_coerce_oauth_tokens(data.get("oauth_tokens")),
            # Additive optional fields; absent in older files -> None -> the
            # gateway's provider-aware defaults apply.
            stt_enabled=_coerce_optional_bool(data.get("stt_enabled")),
            stt_provider=_coerce_optional_text(data.get("stt_provider")),
            stt_model=_coerce_optional_text(data.get("stt_model")),
            # Additive optional field; absent in older files -> None.
            telegram_bot_token=data.get("telegram_bot_token"),
            # Additive optional section; absent in older files -> empty mapping.
            gateway=_coerce_gateway(data.get("gateway", {})),
            # Additive optional field; absent in older files -> ask.
            permission_mode=_coerce_permission_mode(data.get("permission_mode")),
            # Additive optional field; absent in older files -> None (use default).
            lsp_enabled=data.get("lsp_enabled"),
            # Additive optional field; absent in older files -> None (enabled).
            eval_enabled=data.get("eval_enabled"),
            # Additive optional field; absent in older files -> None (enabled).
            subagents_enabled=data.get("subagents_enabled"),
            # Additive optional field; absent in older files -> None (enabled).
            skills_enabled=data.get("skills_enabled"),
            # Additive optional field; absent in older files -> None (default 95%).
            compression_threshold=_coerce_compression_threshold(data.get("compression_threshold")),
            context_usage_reminders_enabled=_coerce_optional_bool(data.get("context_usage_reminders_enabled")),
            # Additive optional field; absent in older files -> empty mapping.
            custom_endpoints=_coerce_custom_endpoints(data.get("custom_endpoints")),
            usage_pricing=data["usage_pricing"] if isinstance(data.get("usage_pricing"), dict) else {},
            # Additive optional field; absent in older files -> None.
            cloudflare_account_id=_coerce_optional_text(data.get("cloudflare_account_id")),
            bedrock_region=_coerce_optional_text(data.get("bedrock_region")),
            bedrock_sso_start_url=_coerce_optional_text(data.get("bedrock_sso_start_url")),
            bedrock_sso_region=_coerce_optional_text(data.get("bedrock_sso_region")),
        )

    def to_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "active_provider": self.active_provider,
            "active_model": self.active_model,
            "active_thinking_effort": self.active_thinking_effort,
            "active_theme": self.active_theme,
            "discovery_tips": self.discovery_tips,
            "api_keys": self.api_keys,
            "agent_models": self.agent_models,
            "model_slots": self.model_slots,
            "trusted_hook_projects": self.trusted_hook_projects,
            "trusted_mcp_projects": self.trusted_mcp_projects,
            "trusted_lsp_projects": self.trusted_lsp_projects,
            "mcp_local_servers": self.mcp_local_servers,
            "mcp_project_server_overrides": self.mcp_project_server_overrides,
            "web_search_backend": self.web_search_backend,
            "web_search_base_url": self.web_search_base_url,
            "web_search_mode": self.web_search_mode,
            "oauth_tokens": self.oauth_tokens,
            "stt_enabled": self.stt_enabled,
            "stt_provider": self.stt_provider,
            "stt_model": self.stt_model,
            "telegram_bot_token": self.telegram_bot_token,
            "gateway": self.gateway,
            "permission_mode": _coerce_permission_mode(self.permission_mode),
            "lsp_enabled": self.lsp_enabled,
            "eval_enabled": self.eval_enabled,
            "subagents_enabled": self.subagents_enabled,
            "skills_enabled": self.skills_enabled,
            "compression_threshold": self.compression_threshold,
            "context_usage_reminders_enabled": self.context_usage_reminders_enabled,
            "custom_endpoints": self.custom_endpoints,
            "usage_pricing": self.usage_pricing,
            "cloudflare_account_id": self.cloudflare_account_id,
            "bedrock_region": self.bedrock_region,
            "bedrock_sso_start_url": self.bedrock_sso_start_url,
            "bedrock_sso_region": self.bedrock_sso_region,
        }

    def get_api_key(self, provider: str) -> Optional[str]:
        return self.api_keys.get(provider)

    def get_agent_model(self, role: str) -> Optional[dict]:
        """Return the saved override for a role, or None when it inherits."""
        return self.agent_models.get(role)

    def set_agent_model(self, role: str, provider: str, model: str, thinking_effort: Optional[str] = None) -> None:
        """Record a per-role model override (provider and model are required)."""
        entry = {"provider": provider, "model": model}
        if thinking_effort:
            entry["thinking_effort"] = thinking_effort
        self.agent_models[role] = entry

    def clear_agent_model(self, role: str) -> None:
        """Remove a per-role override so the role inherits the active model."""
        self.agent_models.pop(role, None)

    def get_model_slot(self, slot: str) -> Optional[dict]:
        """Return the saved override for an operational slot, or None when it inherits."""
        return self.model_slots.get(slot)

    def set_model_slot(self, slot: str, provider: str, model: str) -> None:
        """Pin an operational slot to a provider/model (both are required)."""
        self.model_slots[slot] = {"provider": provider, "model": model}

    def clear_model_slot(self, slot: str) -> None:
        """Remove a slot override so the slot inherits the active model."""
        self.model_slots.pop(slot, None)

    def set_api_key(self, provider: str, api_key: str) -> None:
        if api_key:
            self.api_keys[provider] = api_key

    def has_api_key(self, provider: str) -> bool:
        return bool(self.get_api_key(provider))

    def get_oauth_token(self, provider: str) -> Optional[dict]:
        """Return the stored OAuth token dict for a provider, or None."""
        return self.oauth_tokens.get(provider)

    def set_oauth_token(self, provider: str, token: dict) -> None:
        """Persist an OAuth token dict (serialized OAuthTokens) for a provider."""
        if token:
            self.oauth_tokens[provider] = dict(token)

    def clear_oauth_token(self, provider: str) -> None:
        """Remove stored OAuth credentials for a provider (sign out)."""
        self.oauth_tokens.pop(provider, None)

    def has_oauth_token(self, provider: str) -> bool:
        return bool(self.get_oauth_token(provider))

    def is_hook_project_trusted(self, project_path) -> bool:
        return str(Path(project_path).resolve()) in self.trusted_hook_projects

    def trust_hook_project(self, project_path) -> None:
        resolved = str(Path(project_path).resolve())
        if resolved not in self.trusted_hook_projects:
            self.trusted_hook_projects.append(resolved)

    def is_mcp_project_trusted(self, project_path) -> bool:
        return str(Path(project_path).resolve()) in self.trusted_mcp_projects

    def trust_mcp_project(self, project_path) -> None:
        resolved = str(Path(project_path).resolve())
        if resolved not in self.trusted_mcp_projects:
            self.trusted_mcp_projects.append(resolved)

    def is_lsp_project_trusted(self, project_path) -> bool:
        return str(Path(project_path).resolve()) in self.trusted_lsp_projects

    def trust_lsp_project(self, project_path) -> None:
        resolved = str(Path(project_path).resolve())
        if resolved not in self.trusted_lsp_projects:
            self.trusted_lsp_projects.append(resolved)


class SettingsStore:
    """Filesystem-backed CLI settings store."""

    def __init__(self, root: Optional[Path] = None) -> None:
        self.root = (root or default_state_dir()).expanduser()
        self.path = self.root / "settings.json"

    def load(self) -> CliSettings:
        if not self.path.exists():
            settings = CliSettings()
            settings._merge_base = copy.deepcopy(settings.to_dict())
            return settings
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            settings = CliSettings.from_dict(data)
        except json.JSONDecodeError as exc:
            raise SettingsStoreError(f"Settings file is not valid JSON: {self.path}") from exc
        # The merge base is what this process understood, not the raw file:
        # a key it never saw (newer schema, hand-edit) must survive its save.
        settings._merge_base = copy.deepcopy(settings.to_dict())
        if isinstance(data, dict) and "schema_version" in data:
            settings._merge_base["schema_version"] = data["schema_version"]
        return settings

    def save(self, settings: CliSettings) -> None:
        """Write this instance's changes, keeping concurrent writers' fields."""
        lock = FileLock(f"{self.path}.lock")
        try:
            lock.acquire(timeout=SETTINGS_LOCK_TIMEOUT_SECONDS)
        except FileLockTimeout as exc:
            raise SettingsStoreError(f"Timed out locking the settings file: {self.path}") from exc
        try:
            merged = self._merged_document(settings)
            # Concurrent, individually valid edits can combine an adapter change
            # with identities valid only for the old adapter. Check the merged
            # restrictions under the lock, before writing any fields or tokens.
            # Do not replace the document with the coerced result: unknown
            # fields from newer writers must continue to survive the merge.
            _coerce_gateway(merged.get("gateway", {}))
            payload = json.dumps(merged, indent=2, sort_keys=True)
            write_private_text(self.path, payload + "\n")
        finally:
            lock.release()
        # The writer's next diff must use what it knows, not merged disk fields
        # or concurrent values that were never incorporated into this object.
        settings._merge_base = copy.deepcopy(settings.to_dict())

    def _merged_document(self, settings: CliSettings) -> dict[str, Any]:
        current = settings.to_dict()
        if settings._merge_base is None:
            return current
        return _merge_settings_documents(settings._merge_base, current, self._read_document())

    def _read_document(self) -> dict[str, Any]:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (json.JSONDecodeError, OSError) as exc:
            raise SettingsStoreError(f"Settings file is not valid JSON: {self.path}") from exc
        return raw if isinstance(raw, dict) else {}
