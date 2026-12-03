"""Model-catalog inspection and optional runtime catalog overlays.

Backs ``kolega-code models list`` and ``kolega-code models refresh``.

Bundled catalogs are snapshots taken when a Kolega Code release is cut, so a
model published after that release is unknown to them. ``models refresh``
fetches a provider's live catalog once, on request, and caches the result in
the state directory; the cache is merged into ``MODEL_SPECS`` at CLI startup.
Startup itself never touches the network, and cached entries are never marked
``featured`` — Settings pickers lead with the release's curated set, while
sub-agent prompts keep showing the featured set alone.
"""

from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path
from typing import Any, Optional, Sequence

from kolega_code.config import ModelProvider
from kolega_code.llm.cloudflare_workers_ai import normalize_account_id
from kolega_code.llm.specs import MODEL_SPECS, is_featured_model
from kolega_code.llm.specs import cloudflare_workers_ai_catalog as cloudflare_workers_ai
from kolega_code.llm.specs import bedrock_catalog as bedrock
from kolega_code.llm.specs import mistral_catalog as mistral
from kolega_code.llm.specs import ollama_cloud_catalog as ollama_cloud
from kolega_code.llm.specs import openrouter_catalog as openrouter
from kolega_code.llm.specs import perplexity_catalog as perplexity
from kolega_code.llm.specs import tinker_catalog as tinker
from kolega_code.llm.specs import vercel_ai_gateway_catalog as vercel_ai_gateway
from kolega_code.llm.specs.validation import validate_model_spec
from kolega_code.llm.specs.accessors import get_model_pricing
from kolega_code.llm.specs.pricing import pricing_datetime, pricing_is_newer, pricing_to_json

from .provider_registry import PROVIDER_LABELS, get_ui_model, rebuild_ui_model_options
from .session_store import default_state_dir
from .settings import SettingsStore, SettingsStoreError

# Overlay sources keyed by provider value. Each entry exposes PROVIDER,
# MODELS_URL, CACHE_FILENAME, fetch_models(), catalog_entries(), load_cache()
# and save_cache(). The Perplexity entry is a duck-typed catalog object rather
# than a module — same contract. An entry that publishes ``API_KEY_ENV`` is
# authenticated: ``models refresh`` resolves that credential and passes it to
# ``fetch_models(api_key=...)``; every other source is fetched anonymously. An
# entry that also publishes ``ACCOUNT_ID_ENV`` is account-scoped and receives
# ``account_id=...`` too.
OVERLAY_SOURCES = {
    mistral.PROVIDER: mistral,
    ollama_cloud.PROVIDER: ollama_cloud,
    openrouter.PROVIDER: openrouter,
    vercel_ai_gateway.PROVIDER: vercel_ai_gateway,
    tinker.PROVIDER: tinker,
    perplexity.AGENT_PROVIDER: perplexity.AGENT_CATALOG,
    cloudflare_workers_ai.PROVIDER: cloudflare_workers_ai,
    bedrock.PROVIDER: bedrock,
}

# Capture the release snapshot before startup applies any runtime caches.
# ``MODEL_SPECS`` is mutated by overlays, so consulting it during a later
# ``models refresh`` would misclassify already-cached IDs as bundled.
_BUNDLED_MODELS = {
    provider: frozenset(model for provider_value, model in MODEL_SPECS if provider_value == provider)
    for provider in OVERLAY_SOURCES
}


def _overlay_module(catalog: str) -> Any:
    module = OVERLAY_SOURCES.get(catalog)
    if module is None:
        raise ValueError(
            f"No refreshable catalog for provider '{catalog}'. Valid: {', '.join(sorted(OVERLAY_SOURCES))}"
        )
    return module


def _overlay_api_key(provider: str, env_name: str) -> Optional[str]:
    """Resolve the credential an authenticated overlay needs.

    Mirrors ``config._api_key_for_provider`` precedence: an exported environment
    variable wins over a key saved in Settings. The CLI never reads the repo
    ``.env``, so a key saved through onboarding/Settings is the common case. An
    unreadable settings file degrades to "no key" instead of aborting the
    command with a traceback.
    """
    key = (os.environ.get(env_name) or "").strip()
    if key:
        return key
    try:
        stored = SettingsStore().load().get_api_key(provider)
    except (SettingsStoreError, OSError):
        return None
    return (stored or "").strip() or None


def _overlay_account_id(env_name: str, setting_name: str) -> Optional[str]:
    """Resolve an account-scoped overlay's account ID: environment first, then Settings."""
    value = (os.environ.get(env_name) or "").strip()
    if not value:
        try:
            value = str(getattr(SettingsStore().load(), setting_name, None) or "").strip()
        except (SettingsStoreError, OSError):
            return None
    try:
        return normalize_account_id(value)
    except ValueError:
        return None


def _overlay_fetch_kwargs(provider: str, module: Any) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """Return ``(fetch kwargs, error message)`` for one overlay source."""
    env_name = getattr(module, "API_KEY_ENV", None)
    if not env_name:
        return {}, None
    api_key = _overlay_api_key(provider, str(env_name))
    if not api_key:
        return None, f"Refreshing the {provider} catalog needs {env_name} (or a key saved in Settings)."
    kwargs: dict[str, Any] = {"api_key": api_key}
    account_env = getattr(module, "ACCOUNT_ID_ENV", None)
    if account_env:
        account_id = _overlay_account_id(str(account_env), str(getattr(module, "ACCOUNT_ID_SETTING", "")))
        if not account_id:
            return None, (
                f"Refreshing the {provider} catalog needs {account_env} (or an account ID saved in Settings)."
            )
        kwargs["account_id"] = account_id
    return kwargs, None


def _catalog_env_names(catalog: str) -> tuple[str, str]:
    upper = catalog.upper()
    return f"KOLEGA_CODE_{upper}_CATALOG", f"KOLEGA_CODE_DISABLE_{upper}_CATALOG"


# OpenRouter's pin/disable env vars, kept as module constants for back-compat
# (tests and docs reference them by name).
CATALOG_PATH_ENV, CATALOG_DISABLE_ENV = _catalog_env_names(openrouter.PROVIDER)

SORT_CHOICES = ("popularity", "id")


def overlay_path(
    state_dir: Optional[Path] = None,
    env: Optional[dict[str, str]] = None,
    catalog: str = openrouter.PROVIDER,
) -> Path:
    """Resolve an overlay cache path for ``catalog``."""
    module = _overlay_module(catalog)
    environ = env if env is not None else dict(os.environ)
    path_env, _ = _catalog_env_names(catalog)
    override = environ.get(path_env)
    if override:
        return Path(override).expanduser()
    root = state_dir or default_state_dir(environ)
    return Path(root).expanduser() / module.CACHE_FILENAME


def overlay_disabled(env: Optional[dict[str, str]] = None, catalog: str = openrouter.PROVIDER) -> bool:
    environ = env if env is not None else dict(os.environ)
    _, disable_env = _catalog_env_names(catalog)
    value = (environ.get(disable_env) or "").strip().lower()
    return value not in ("", "0", "false", "no")


def apply_catalog_overlay(
    state_dir: Optional[Path] = None,
    env: Optional[dict[str, str]] = None,
    catalog: str = openrouter.PROVIDER,
) -> int:
    """Merge a cached ``catalog`` overlay into ``MODEL_SPECS``; return entries added.

    Bundled capabilities always win; validated newer pricing can be replaced. Any
    failure is silent by design — the bundled snapshot is a complete catalog on
    its own, and no CLI command should fail because a cache file is unreadable.
    """
    module = _overlay_module(catalog)
    if overlay_disabled(env, catalog=catalog):
        return 0
    path = overlay_path(state_dir, env, catalog=catalog)
    entries = module.load_cache(path)
    if not entries:
        return 0

    added = 0
    for identifier, spec in entries:
        key = (module.PROVIDER, identifier)
        if key in MODEL_SPECS:
            candidate = spec.get("pricing")
            if (
                isinstance(candidate, dict)
                and (candidate.get("provider"), candidate.get("model")) == key
                and pricing_is_newer(candidate, MODEL_SPECS[key].get("pricing"))
            ):
                MODEL_SPECS[key] = dict(MODEL_SPECS[key], pricing=pricing_to_json(candidate))
            continue
        try:
            validate_model_spec(spec)
        except ValueError:
            continue
        # Overlay models are never featured: the picker keeps showing the
        # release's reviewed most-used set.
        merged = {key_name: value for key_name, value in spec.items() if key_name not in {"featured", "pricing"}}
        try:
            pricing = pricing_to_json(spec["pricing"])
            if (pricing["provider"], pricing["model"]) == key:
                merged["pricing"] = pricing
        except (ValueError, TypeError, KeyError):
            pass
        MODEL_SPECS[key] = merged
        added += 1

    if added:
        rebuild_ui_model_options()
    return added


def apply_all_catalog_overlays(state_dir: Optional[Path] = None) -> int:
    """Merge every configured catalog overlay; return total entries added."""
    total = 0
    for catalog in OVERLAY_SOURCES:
        total += apply_catalog_overlay(state_dir, catalog=catalog)
    return total


def catalog_rows(
    *,
    provider: Optional[str] = None,
    featured_only: bool = False,
    sort: str = "popularity",
) -> list[dict[str, Any]]:
    """Return one row per catalogued model, in catalog order by default.

    ``MODEL_SPECS`` preserves insertion order, and for a gateway provider that
    order is its own usage ranking, so ``rank`` is meaningful per provider.
    """
    if sort not in SORT_CHOICES:
        raise ValueError(f"Unsupported sort {sort!r}. Valid values: {', '.join(SORT_CHOICES)}")

    rows: list[dict[str, Any]] = []
    ranks: dict[str, int] = {}
    featured_providers = {key[0] for key, spec in MODEL_SPECS.items() if spec.get("featured", False)}
    for provider_value, model in MODEL_SPECS:
        ranks[provider_value] = ranks.get(provider_value, 0) + 1
        if provider is not None and provider_value != provider:
            continue
        featured = is_featured_model(provider_value, model)
        if featured_only and provider_value in featured_providers and not featured:
            continue
        option = get_ui_model(provider_value, model)
        specs = MODEL_SPECS[(provider_value, model)]
        rows.append(
            {
                "rank": ranks[provider_value],
                "provider": provider_value,
                "model": model,
                "context_length": int(specs["context_length"]),
                "max_completion_tokens": int(specs["max_completion_tokens"]),
                "supports_vision": bool(specs.get("supports_vision", False)),
                "thinking_efforts": list(option.thinking_efforts) if option else [],
                "default_thinking_effort": option.default_thinking_effort if option else None,
                "featured": featured,
                "pricing": get_model_pricing(provider_value, model),
            }
        )

    if sort == "id":
        rows.sort(key=lambda row: (row["provider"], row["model"]))
    return rows


def format_rows(rows: Sequence[dict[str, Any]], *, pricing: bool = False) -> str:
    """Render catalog rows as an aligned plain-text table."""
    if not rows:
        return "No models matched."

    header = ("RANK", "PROVIDER", "MODEL", "CONTEXT", "MAX OUT", "VISION", "EFFORTS", "DEFAULT", "")
    body = [
        (
            str(row["rank"]),
            row["provider"],
            row["model"],
            f"{row['context_length']:,}",
            f"{row['max_completion_tokens']:,}",
            "yes" if row["supports_vision"] else "no",
            ",".join(row["thinking_efforts"]) or "-",
            row["default_thinking_effort"] or "-",
            "*" if row["featured"] else "",
        )
        for row in rows
    ]
    widths = [max(len(str(cell)) for cell in column) for column in zip(header, *body)]
    lines = ["  ".join(str(cell).ljust(width) for cell, width in zip(row, widths)).rstrip() for row in (header, *body)]
    if any(row["featured"] for row in rows):
        lines.append("")
        lines.append("* listed in the model picker and offered to sub-agents; other models work by exact id.")
    if pricing:
        lines.append("")
        for row in rows:
            card = row.get("pricing")
            identity = f"{row['provider']}/{row['model']}"
            if not card:
                lines.append(f"{identity}: pricing unavailable (no validated exact-route card)")
                continue
            denomination = card.get("currency") or card.get("denomination") or "-"
            status = card["status"]
            if status == "priced":
                rates = ", ".join(f"{name}={rate}" for name, rate in card.get("rates", {}).items())
                text = f"{denomination} {card.get('unit', 'per_million_tokens')}: {rates or 'see component schedules'}"
                if card.get("schedules"):
                    text += " [tiered/scheduled; conditions apply]"
            else:
                text = card.get("reason", status)
            age = (dt.datetime.now(dt.timezone.utc) - pricing_datetime(card["checked_at"])).days
            lines.append(f"{identity}: {status} · {text}")
            lines.append(
                f"  {card['pricing_id']} · checked {card['checked_at']}"
                + (" · due for review (>30 days)" if age > 30 else "")
            )
            if card.get("conditions"):
                lines.append("  Applies: " + json.dumps(card["conditions"], sort_keys=True))
            if card.get("default_context"):
                lines.append("  Documented defaults: " + json.dumps(card["default_context"], sort_keys=True))
            for schedule in card.get("schedules", []):
                when = json.dumps(schedule.get("when", schedule.get("conditions", {})), sort_keys=True)
                rates = ", ".join(f"{name}={rate}" for name, rate in schedule.get("rates", {}).items())
                lines.append(f"  {schedule.get('mode', 'whole_request')} {schedule.get('id', '')} {when}: {rates}")
            for component in card.get("components", []):
                lines.append(
                    f"  Component {component['name']}: {component['rate']} {denomination}"
                    f" {component.get('unit', 'per_request')}"
                    f" · quantity={component.get('quantity', component['name'])}"
                    + (f" · {json.dumps(component['when'], sort_keys=True)}" if component.get("when") else "")
                )
            for source in card["sources"]:
                lines.append(f"  {source.get('url', 'Operator settings')} [{source['model_id']}]")
    return "\n".join(lines)


def _resolve_provider(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    normalized = value.strip().lower()
    try:
        ModelProvider(normalized)
    except ValueError as exc:
        valid = ", ".join(sorted({provider.value for provider in PROVIDER_LABELS}))
        raise ValueError(f"Unsupported provider '{value}'. Valid providers: {valid}") from exc
    return normalized


def run_models_list(args: Any, printer) -> int:
    """Handle ``kolega-code models list``."""
    provider = _resolve_provider(getattr(args, "provider", None))
    rows = catalog_rows(
        provider=provider,
        featured_only=bool(getattr(args, "featured", False)),
        sort=getattr(args, "sort", "popularity"),
    )
    if getattr(args, "json", False):
        printer(json.dumps(rows, indent=2))
    else:
        printer(format_rows(rows, pricing=bool(getattr(args, "pricing", False))))
    return 0


def run_models_refresh(args: Any, printer, error_printer) -> int:
    """Handle ``kolega-code models refresh``."""
    provider = _resolve_provider(getattr(args, "provider", None)) or openrouter.PROVIDER
    module = OVERLAY_SOURCES.get(provider)
    if module is None:
        error_printer(f"No refreshable catalog for provider '{provider}'. Valid: {', '.join(sorted(OVERLAY_SOURCES))}.")
        return 2

    fetch_kwargs, credential_error = _overlay_fetch_kwargs(provider, module)
    if credential_error is not None:
        error_printer(credential_error)
        return 2
    assert fetch_kwargs is not None

    printer(f"Fetching {module.MODELS_URL} ...")
    try:
        payload = module.fetch_models(**fetch_kwargs)
        entries = module.catalog_entries(payload)
    except Exception as exc:  # noqa: BLE001 - surface the cause, whatever the transport raised
        error_printer(f"Could not refresh the {provider} catalog: {exc}")
        return 1

    bundled = _BUNDLED_MODELS[provider]
    path = overlay_path(getattr(args, "state_dir", None), catalog=provider)
    previous_entries = module.load_cache(path)
    previously_cached = {identifier for identifier, _ in previous_entries}

    # Runtime overlays are additive discovery, not an authoritative retirement
    # mechanism. Preserve IDs learned by earlier refreshes when a later live
    # response omits them; freshly fetched specs win for IDs still present.
    cache_by_id = dict(previous_entries)
    cache_by_id.update(entries)
    cached_entries = sorted(cache_by_id.items())
    new_models = [identifier for identifier, _ in cached_entries if identifier not in bundled]

    module.save_cache(path, cached_entries, fetched_at=dt.datetime.now(dt.timezone.utc).isoformat())

    added = [
        identifier for identifier, _ in entries if identifier not in bundled and identifier not in previously_cached
    ]
    printer(
        f"Cached {len(cached_entries)} models to {path}.\n"
        f"{len(new_models)} not in the bundled catalog ({len(added)} new since the last refresh)."
    )
    if added:
        printer("Newly available: " + ", ".join(sorted(added)[:20]) + ("..." if len(added) > 20 else ""))
    if overlay_disabled(catalog=provider):
        _, disable_env = _catalog_env_names(provider)
        printer(f"NOTE: {disable_env} is set, so the cache is ignored at startup.")
    return 0
