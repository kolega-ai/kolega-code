from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from kolega_code import AgentConfig, ModelConfig, ModelProvider
from kolega_code.agent.model_routing import provider_is_configured
from kolega_code.auth.aws_sso import AwsSsoCredentialManager, AwsSsoTokens
from kolega_code.cli import model_catalog
from kolega_code.cli.config import (
    API_KEY_ENV,
    API_KEY_ENV_ALIASES,
    CliConfigError,
    CliConfigOverrides,
    build_agent_config,
    config_summary,
    key_status,
    provider_api_key_env_names,
    provider_connection_kwargs,
    resolved_bedrock_region,
)
from kolega_code.cli.provider_registry import (
    PROVIDER_DEFAULT_MODEL,
    PROVIDER_LABELS,
    UI_DEFAULT_MODEL,
    UI_DEFAULT_PROVIDER,
    default_model_for_provider,
    ui_model_options,
)
from kolega_code.cli.settings import CliSettings, SettingsStore
from kolega_code.llm import bedrock
from kolega_code.llm.specs import bedrock_catalog
from kolega_code.llm.specs import get_model_specs, model_is_known
from kolega_code.security.secrets import SECRET_PLACEHOLDER, redact_secrets

pytestmark = pytest.mark.usefixtures("isolated_cli_env")

PROVIDER = ModelProvider.BEDROCK
MODEL = bedrock_catalog.DEFAULT_MODEL
FAKE_KEY = "abk_FAKE_bedrock_bearer_credential_for_tests"
SAVED_KEY = "abk_FAKE_saved_bedrock_bearer_credential"
REGION = "us-east-1"
BASE_URL = f"https://bedrock-runtime.{REGION}.amazonaws.com"
ENV_CREDS = {"AWS_ACCESS_KEY_ID": "AKIAFAKEACCESSKEY", "AWS_SECRET_ACCESS_KEY": "fake-secret-access-key"}


def _route() -> ModelConfig:
    return ModelConfig(provider=PROVIDER, model=MODEL)


def _env(**extra: str) -> dict[str, str]:
    """The isolated process environment plus overrides: what ``build_agent_config`` would load."""
    env = dict(os.environ)
    for key, value in extra.items():
        if value == "":
            env.pop(key, None)
        else:
            env[key] = value
    return env


def _sso_tokens(**overrides: Any) -> AwsSsoTokens:
    values: dict[str, Any] = {
        "start_url": "https://d-fake.awsapps.com/start",
        "sso_region": "us-east-1",
        "client_id": "fake-client-id",
        "client_secret": "fake-client-secret",
        "client_secret_expires_at": time.time() + 86_400,
        "access_token": "fake-access-token",
        "refresh_token": "fake-refresh-token",
        "access_expires_at": time.time() + 3_600,
        "account_id": "123456789012",
        "account_name": "Fake Sandbox",
        "role_name": "Engineer",
    }
    values.update(overrides)
    return AwsSsoTokens(**values)


# ---------------------------------------------------------------- public config


def test_public_config_accepts_bedrock_and_keeps_existing_defaults() -> None:
    config = AgentConfig(
        bedrock_api_key=FAKE_KEY, bedrock_region=" US-East-1 ", long_context_config=_route(), fast_config=_route()
    )

    assert ModelProvider("bedrock") is PROVIDER
    assert list(ModelProvider)[-1] is PROVIDER
    assert config.get_api_key(PROVIDER) == FAKE_KEY
    assert config.bedrock_region == REGION
    assert config.llm_client_kwargs(_route()) == {"base_url": BASE_URL, "region": REGION}
    assert config.get_token_manager(PROVIDER) is None
    defaults = AgentConfig(anthropic_api_key="fake-anthropic-key")
    assert defaults.bedrock_api_key is None and defaults.bedrock_region is None
    assert defaults.long_context_config.provider is ModelProvider.ANTHROPIC
    assert defaults.long_context_config.model == "claude-opus-5"
    assert defaults.fast_config.model == "claude-haiku-4-5-20251001"
    assert "bedrock_api_key" not in config_summary(config)


def test_public_config_rejects_a_malformed_region() -> None:
    with pytest.raises(ValidationError, match="AWS region"):
        AgentConfig(bedrock_api_key=FAKE_KEY, bedrock_region="not-a-region", long_context_config=_route())


@pytest.mark.parametrize("slot", ["active", "fast", "role"])
def test_public_config_requires_region_for_every_route(slot: str) -> None:
    values: dict[str, Any] = {"anthropic_api_key": "fake-anthropic-key", "bedrock_api_key": FAKE_KEY}
    if slot == "active":
        values["long_context_config"] = _route()
    elif slot == "fast":
        values["fast_config"] = _route()
    else:
        values["agent_models"] = {"investigation": _route()}

    with pytest.raises(ValidationError, match="Missing AWS region"):
        AgentConfig(**values)


def test_public_config_builds_an_in_memory_credential_manager_from_stored_sign_in() -> None:
    config = AgentConfig(
        bedrock_region=REGION,
        bedrock_sso_tokens=_sso_tokens().model_dump(mode="json"),
        long_context_config=_route(),
        fast_config=_route(),
    )

    manager = config.get_token_manager(PROVIDER)

    assert isinstance(manager, AwsSsoCredentialManager)
    assert manager.tokens.account_id == "123456789012"
    assert config.bedrock_sso_tokens is not None
    assert "bedrock_sso_tokens" not in config.model_dump()


# ---------------------------------------------------------------- CLI: API key


@pytest.mark.parametrize("env_key", [None, "", FAKE_KEY])
def test_cli_key_environment_over_settings(env_key: str | None, tmp_path: Path) -> None:
    settings = CliSettings(
        api_keys={PROVIDER.value: SAVED_KEY}, bedrock_region=REGION, active_provider=PROVIDER.value, active_model=MODEL
    )

    config = build_agent_config(
        tmp_path,
        CliConfigOverrides(provider=PROVIDER.value, model=MODEL),
        env=_env(**{bedrock.API_KEY_ENV: env_key or ""}),
        settings=settings,
    )

    assert API_KEY_ENV[PROVIDER] == "AWS_BEARER_TOKEN_BEDROCK"
    assert API_KEY_ENV_ALIASES[PROVIDER] == ("BEDROCK_API_KEY",)
    assert provider_api_key_env_names(PROVIDER) == ("AWS_BEARER_TOKEN_BEDROCK", "BEDROCK_API_KEY")
    assert config.bedrock_api_key == (env_key or SAVED_KEY)
    assert config.bedrock_region == REGION
    assert config.long_context_config.provider is PROVIDER
    assert config.fast_config.provider is PROVIDER
    assert settings.get_api_key(PROVIDER.value) == SAVED_KEY


def test_cli_accepts_the_bedrock_api_key_alias(tmp_path: Path) -> None:
    config = build_agent_config(
        tmp_path,
        CliConfigOverrides(provider=PROVIDER.value, model=MODEL),
        env=_env(BEDROCK_API_KEY=FAKE_KEY, AWS_DEFAULT_REGION="eu-west-1"),
        settings=CliSettings(),
    )

    assert config.bedrock_api_key == FAKE_KEY
    assert config.bedrock_region == "eu-west-1"


# ---------------------------------------------------------------- CLI: other credential kinds


def test_cli_sso_sign_in_satisfies_readiness_without_an_api_key(tmp_path: Path) -> None:
    settings = CliSettings(bedrock_region=REGION)
    settings.set_oauth_token(PROVIDER.value, _sso_tokens().model_dump(mode="json"))

    config = build_agent_config(
        tmp_path, CliConfigOverrides(provider=PROVIDER.value, model=MODEL), env=_env(), settings=settings
    )

    assert config.bedrock_api_key is None
    assert config.bedrock_sso_tokens is not None and config.bedrock_sso_tokens["role_name"] == "Engineer"
    assert isinstance(config.get_token_manager(PROVIDER), AwsSsoCredentialManager)
    assert provider_is_configured(config, PROVIDER) is True


@pytest.mark.asyncio
async def test_cli_attaches_a_persisting_credential_manager(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = SettingsStore()
    settings = store.load()
    settings.bedrock_region = REGION
    settings.set_oauth_token(PROVIDER.value, _sso_tokens(access_expires_at=time.time() - 10).model_dump(mode="json"))
    store.save(settings)

    config = build_agent_config(
        tmp_path,
        CliConfigOverrides(provider=PROVIDER.value, model=MODEL),
        env=_env(),
        settings=store.load(),
        settings_store=store,
    )
    manager = config.get_token_manager(PROVIDER)
    assert isinstance(manager, AwsSsoCredentialManager)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"accessToken": "fake-refreshed-access-token", "expiresIn": 28800})

    monkeypatch.setattr(manager, "_http_client", httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    token = await manager.access_token()

    assert token == "fake-refreshed-access-token"
    stored = store.load().get_oauth_token(PROVIDER.value)
    assert stored is not None and stored["access_token"] == "fake-refreshed-access-token"
    assert stored["refresh_token"] == "fake-refresh-token"


def test_cli_environment_credentials_satisfy_readiness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for key, value in {**ENV_CREDS, bedrock.REGION_ENVS[0]: REGION}.items():
        monkeypatch.setenv(key, value)

    config = build_agent_config(
        tmp_path, CliConfigOverrides(provider=PROVIDER.value, model=MODEL), env=_env(), settings=CliSettings()
    )

    assert config.bedrock_api_key is None and config.bedrock_sso_tokens is None
    assert config.bedrock_region == REGION
    assert provider_is_configured(config, PROVIDER) is True


def test_cli_shared_profile_credentials_satisfy_readiness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "credentials"
    path.write_text("[default]\naws_access_key_id = PROFILEKEY\naws_secret_access_key = profile-secret\n", "utf-8")
    monkeypatch.setenv(bedrock.SHARED_CREDENTIALS_FILE_ENV, str(path))
    monkeypatch.setenv(bedrock.REGION_ENVS[0], REGION)

    config = build_agent_config(
        tmp_path, CliConfigOverrides(provider=PROVIDER.value, model=MODEL), env=_env(), settings=CliSettings()
    )

    assert config.bedrock_api_key is None and config.bedrock_region == REGION
    assert provider_is_configured(config, PROVIDER) is True


@pytest.mark.parametrize("slot", ["active", "fast", "role"])
def test_cli_requires_some_credential_for_every_route(tmp_path: Path, slot: str) -> None:
    overrides = CliConfigOverrides(provider="anthropic", model="claude-opus-5")
    settings = CliSettings(bedrock_region=REGION)
    if slot == "active":
        overrides = CliConfigOverrides(provider=PROVIDER.value, model=MODEL)
    elif slot == "fast":
        overrides = CliConfigOverrides(
            provider="anthropic", model="claude-opus-5", fast_provider=PROVIDER.value, fast_model=MODEL
        )
    else:
        settings.agent_models = {"investigation": {"provider": PROVIDER.value, "model": MODEL}}

    with pytest.raises(CliConfigError, match="No Amazon Bedrock credentials"):
        build_agent_config(tmp_path, overrides, env=_env(ANTHROPIC_API_KEY="fake-anthropic-key"), settings=settings)


def test_cli_requires_a_region_only_when_routed(tmp_path: Path) -> None:
    with pytest.raises(CliConfigError, match="Missing AWS region"):
        build_agent_config(
            tmp_path,
            CliConfigOverrides(provider=PROVIDER.value, model=MODEL),
            env=_env(**{bedrock.API_KEY_ENV: FAKE_KEY}),
        )
    with pytest.raises(CliConfigError, match="Invalid AWS region"):
        build_agent_config(
            tmp_path,
            CliConfigOverrides(provider=PROVIDER.value, model=MODEL),
            env=_env(**{bedrock.API_KEY_ENV: FAKE_KEY, bedrock.REGION_ENVS[0]: "mars-north-1"}),
        )
    # An invalid saved region never locks the user out of other providers.
    settings = CliSettings(bedrock_region="mars-north-1")
    config = build_agent_config(
        tmp_path,
        CliConfigOverrides(provider="anthropic", model="claude-opus-5"),
        env=_env(ANTHROPIC_API_KEY="k"),
        settings=settings,
    )
    assert config.bedrock_region is None
    assert settings.bedrock_region == "mars-north-1"


def test_unrouted_bedrock_key_does_not_require_a_region(tmp_path: Path) -> None:
    config = build_agent_config(
        tmp_path,
        CliConfigOverrides(provider="anthropic", model="claude-opus-5"),
        env=_env(ANTHROPIC_API_KEY="k", **{bedrock.API_KEY_ENV: FAKE_KEY}),
        settings=CliSettings(),
    )

    assert config.bedrock_api_key == FAKE_KEY and config.bedrock_region is None
    assert provider_is_configured(config, PROVIDER) is False


def test_provider_is_configured_follows_region_then_any_credential(monkeypatch: pytest.MonkeyPatch) -> None:
    base = AgentConfig(anthropic_api_key="fake-anthropic-key")
    assert provider_is_configured(base, PROVIDER) is False
    keyed = base.model_copy(update={"bedrock_api_key": FAKE_KEY})
    assert provider_is_configured(keyed, PROVIDER) is False
    assert provider_is_configured(keyed.model_copy(update={"bedrock_region": REGION}), PROVIDER) is True
    signed_in = base.model_copy(
        update={"bedrock_region": REGION, "bedrock_sso_tokens": _sso_tokens().model_dump(mode="json")}
    )
    assert provider_is_configured(signed_in, PROVIDER) is True
    for key, value in ENV_CREDS.items():
        monkeypatch.setenv(key, value)
    assert provider_is_configured(base.model_copy(update={"bedrock_region": REGION}), PROVIDER) is True


# ---------------------------------------------------------------- key_status and region helpers


def test_key_status_reports_each_credential_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert key_status(PROVIDER.value, tmp_path, CliSettings()) == "missing — run /login bedrock"

    monkeypatch.setenv(bedrock.API_KEY_ENV, FAKE_KEY)
    assert key_status(PROVIDER.value, tmp_path, CliSettings()) == f"present via {bedrock.API_KEY_ENV}; region missing"
    monkeypatch.setenv(bedrock.REGION_ENVS[1], "eu-west-1")
    assert key_status(PROVIDER.value, tmp_path, CliSettings()) == f"present via {bedrock.API_KEY_ENV}"
    monkeypatch.delenv(bedrock.API_KEY_ENV)
    monkeypatch.delenv(bedrock.REGION_ENVS[1])

    assert key_status(PROVIDER.value, tmp_path, CliSettings(api_keys={PROVIDER.value: SAVED_KEY})) == (
        "present in local settings; region missing"
    )

    for key, value in ENV_CREDS.items():
        monkeypatch.setenv(key, value)
    assert (
        key_status(PROVIDER.value, tmp_path, CliSettings()) == f"present via {bedrock.ACCESS_KEY_ENV}; region missing"
    )

    path = tmp_path / "credentials"
    path.write_text("[default]\naws_access_key_id = PROFILEKEY\naws_secret_access_key = s\n", "utf-8")
    monkeypatch.setenv(bedrock.SHARED_CREDENTIALS_FILE_ENV, str(path))
    for key in ENV_CREDS:
        monkeypatch.delenv(key)
    assert key_status(PROVIDER.value, tmp_path, CliSettings()) == f"profile default in {path}; region missing"

    monkeypatch.setenv(bedrock.SHARED_CREDENTIALS_FILE_ENV, str(tmp_path / "absent"))
    settings = CliSettings(bedrock_region=REGION)
    settings.set_oauth_token(PROVIDER.value, _sso_tokens().model_dump(mode="json"))
    assert (
        key_status(PROVIDER.value, tmp_path, settings) == "signed in with AWS Identity Center as Fake Sandbox/Engineer"
    )


def test_region_helpers_resolve_environment_then_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = CliSettings(bedrock_region="eu-west-1")

    assert resolved_bedrock_region(tmp_path, settings) == "eu-west-1"
    assert provider_connection_kwargs(PROVIDER.value, tmp_path, settings) == {
        "base_url": "https://bedrock-runtime.eu-west-1.amazonaws.com",
        "region": "eu-west-1",
    }
    monkeypatch.setenv(bedrock.REGION_ENVS[0], "ap-southeast-2")
    assert resolved_bedrock_region(tmp_path, settings) == "ap-southeast-2"
    monkeypatch.delenv(bedrock.REGION_ENVS[0])
    with pytest.raises(ValueError, match="AWS region"):
        provider_connection_kwargs(PROVIDER.value, tmp_path, CliSettings())
    assert provider_connection_kwargs("anthropic", tmp_path, CliSettings()) == {}


# ---------------------------------------------------------------- redaction and settings round trip


def test_sso_sign_in_secrets_are_discovered_and_redacted() -> None:
    from kolega_code.cli.main import known_secret_values

    settings = CliSettings(api_keys={PROVIDER.value: FAKE_KEY})
    settings.set_oauth_token(PROVIDER.value, _sso_tokens().model_dump(mode="json"))
    values = known_secret_values(settings, SettingsStore())

    assert {FAKE_KEY, "fake-access-token", "fake-refresh-token", "fake-client-secret"} <= set(values)
    assert redact_secrets("credential was fake-client-secret", values) == f"credential was {SECRET_PLACEHOLDER}"


def test_bedrock_environment_secret_is_redacted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(bedrock.API_KEY_ENV, FAKE_KEY)
    monkeypatch.setenv(bedrock.SECRET_KEY_ENV, "fake-secret-access-key-for-redaction")

    assert redact_secrets(FAKE_KEY, include_environment=True) == SECRET_PLACEHOLDER
    assert redact_secrets("fake-secret-access-key-for-redaction", include_environment=True) == SECRET_PLACEHOLDER


def test_settings_round_trip_keeps_bedrock_fields(tmp_path: Path) -> None:
    store = SettingsStore()
    settings = store.load()
    settings.active_provider = PROVIDER.value
    settings.active_model = MODEL
    settings.bedrock_region = REGION
    settings.bedrock_sso_start_url = "https://d-fake.awsapps.com/start"
    settings.bedrock_sso_region = "eu-west-1"
    settings.set_oauth_token(PROVIDER.value, _sso_tokens().model_dump(mode="json"))
    store.save(settings)

    loaded = store.load()

    assert loaded.bedrock_region == REGION
    assert loaded.bedrock_sso_start_url == "https://d-fake.awsapps.com/start"
    assert loaded.bedrock_sso_region == "eu-west-1"
    stored = loaded.get_oauth_token(PROVIDER.value)
    assert stored is not None and stored["account_id"] == "123456789012"
    config = build_agent_config(tmp_path, env=_env(), settings=loaded)
    assert "fake-refresh-token" not in json.dumps(config_summary(config))
    assert "fake-client-secret" not in json.dumps(config_summary(config))


# ---------------------------------------------------------------- registry and catalog


def test_registry_appends_bedrock_without_changing_existing_ui_defaults() -> None:
    assert list(PROVIDER_LABELS)[-1] is PROVIDER
    assert PROVIDER_LABELS[PROVIDER] == "Amazon Bedrock"
    assert list(PROVIDER_DEFAULT_MODEL)[-1] is PROVIDER
    assert default_model_for_provider(PROVIDER) == MODEL
    assert UI_DEFAULT_PROVIDER == "moonshot"
    assert UI_DEFAULT_MODEL == "kimi-k3"
    featured = [label for label, _value in ui_model_options(PROVIDER.value)]
    assert "Claude Opus 5" in featured


def test_exact_inference_profile_ids_resolve_to_their_catalog_entry() -> None:
    foundation = get_model_specs(PROVIDER, "anthropic.claude-sonnet-5")

    assert model_is_known(PROVIDER, "us.anthropic.claude-sonnet-5")
    assert get_model_specs(PROVIDER, "global.anthropic.claude-sonnet-5") is foundation
    assert not model_is_known(PROVIDER, "mars.anthropic.claude-sonnet-5")


def test_resolve_model_id_prefers_the_global_profile_then_geo() -> None:
    assert bedrock.resolve_model_id("us-east-1", "anthropic.claude-sonnet-5") == "global.anthropic.claude-sonnet-5"
    assert bedrock.resolve_model_id("us-east-1", "us.anthropic.claude-sonnet-5") == "us.anthropic.claude-sonnet-5"
    assert bedrock.resolve_model_id("us-east-1", "uncatalogued.model-v1:0") == "uncatalogued.model-v1:0"


def test_bedrock_is_a_keyless_runtime_catalog_overlay() -> None:
    module = model_catalog.OVERLAY_SOURCES[PROVIDER.value]

    kwargs, error = model_catalog._overlay_fetch_kwargs(PROVIDER.value, module)
    assert kwargs == {} and error is None
    assert module.CACHE_FILENAME == "bedrock_models.json"
    assert getattr(module, "API_KEY_ENV", None) is None
