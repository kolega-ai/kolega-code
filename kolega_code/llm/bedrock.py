"""Connection details for the Amazon Bedrock provider (no vendor SDK imports)."""

from __future__ import annotations

import configparser
import dataclasses
import os
import re
from pathlib import Path
from typing import Any, Mapping, Optional

from .specs import get_model_specs

PROVIDER = "bedrock"
API_KEY_ENV = "AWS_BEARER_TOKEN_BEDROCK"
API_KEY_ALIASES = ("BEDROCK_API_KEY",)
REGION_ENVS = ("AWS_REGION", "AWS_DEFAULT_REGION")
RUNTIME_HOST = "bedrock-runtime.{region}.amazonaws.com"
COMPAT_TABLE_URL = "https://docs.aws.amazon.com/bedrock/latest/userguide/models-api-compatibility.html"

ACCESS_KEY_ENV = "AWS_ACCESS_KEY_ID"
SECRET_KEY_ENV = "AWS_SECRET_ACCESS_KEY"
SESSION_TOKEN_ENV = "AWS_SESSION_TOKEN"
PROFILE_ENV = "AWS_PROFILE"
SHARED_CREDENTIALS_FILE_ENV = "AWS_SHARED_CREDENTIALS_FILE"

AUTH_API_KEY = "api_key"
AUTH_SSO = "sso"
AUTH_ENV = "env"
AUTH_PROFILE = "profile"

_REGION_PATTERN = re.compile(r"^[a-z]{2}(-gov)?(-[a-z]+)*-\d$")
# Profile prefixes that only apply to part of a geography, checked before the partition-wide ones.
_GEO_PREFIXES_BY_REGION = (
    ("us-gov-", ("us-gov.",)),
    ("ap-southeast-2", ("au.",)),
    ("ap-southeast-4", ("au.",)),
    ("ap-south-", ("in.",)),
    ("jp-", ("jp.",)),
    ("ap-northeast-1", ("jp.",)),
)
_PARTITION_PREFIXES = (
    (("us-", "ca-", "sa-", "mx-"), ("us.",)),
    (("eu-", "me-", "af-", "il-"), ("eu.",)),
    (("ap-",), ("apac.",)),
)
_UNSUPPORTED_PROFILE_KEYS = ("credential_process", "credential_source", "sso_start_url", "sso_session", "role_arn")


class UnsupportedCredentialMethodError(ValueError):
    """The selected shared-credentials profile needs a mechanism this provider does not run."""


@dataclasses.dataclass(frozen=True, slots=True)
class BedrockCredentials:
    access_key: str
    secret_key: str
    session_token: Optional[str] = None
    expiration: Optional[float] = None


def normalize_region(value: Any) -> Optional[str]:
    """Return the canonical region, ``None`` when blank, or raise ``ValueError``."""
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text:
        return None
    if not _REGION_PATTERN.fullmatch(text):
        raise ValueError(
            "The AWS region must look like us-east-1, eu-west-1 or us-gov-west-1 "
            f"(set {REGION_ENVS[0]} or enter it in Settings → Providers)."
        )
    return text


def normalize_sso_region(value: Any) -> Optional[str]:
    region = normalize_region(value)
    if region is None and value is not None and str(value).strip():
        raise ValueError("The IAM Identity Center region must look like us-east-1 or eu-west-1.")
    return region


def runtime_base_url(region: str) -> str:
    return f"https://{RUNTIME_HOST.format(region=region)}"


def region_source(env: Mapping[str, str], settings: Any = None) -> tuple[Optional[str], str]:
    """The raw region and where it came from: the environment wins over Settings."""
    for name in REGION_ENVS:
        from_env = (env.get(name) or "").strip()
        if from_env:
            return from_env, name
    return (getattr(settings, "bedrock_region", None) if settings else None), "the AWS region saved in Settings"


def connection_kwargs(region: Optional[str]) -> dict[str, Any]:
    if not region:
        raise ValueError(
            f"Amazon Bedrock needs an AWS region: set {REGION_ENVS[0]} or enter it in Settings → Providers."
        )
    return {"base_url": runtime_base_url(region), "region": region}


def env_connection_kwargs(environ: Mapping[str, str]) -> dict[str, Any]:
    return connection_kwargs(normalize_region(environ.get(REGION_ENVS[0]) or environ.get(REGION_ENVS[1])))


def resolve_model_id(region: str, model: str) -> str:
    """The wire ``modelId``: the documented global inference profile, else a geo profile that fits the region."""
    try:
        specs = get_model_specs(PROVIDER, model)
    except ValueError:
        return model
    profiles = specs.get("bedrock_profiles") or {}
    geo_ids = tuple(profiles.get("geo") or ())
    global_id = profiles.get("global")
    if model in geo_ids or model == global_id:
        return model
    if global_id:
        return str(global_id)
    ordered_prefixes: list[str] = []
    for start, prefixes in _GEO_PREFIXES_BY_REGION:
        if region.startswith(start):
            ordered_prefixes.extend(prefixes)
    for starts, prefixes in _PARTITION_PREFIXES:
        if region.startswith(starts):
            ordered_prefixes.extend(prefixes)
    for prefix in ordered_prefixes:
        for candidate in geo_ids:
            if candidate.startswith(prefix):
                return candidate
    return model


def stored_api_key(settings: Any = None) -> Optional[str]:
    getter = getattr(settings, "get_api_key", None)
    value = getter(PROVIDER) if callable(getter) else None
    return value.strip() or None if isinstance(value, str) else None


def stored_sso_tokens(settings: Any = None) -> Optional[dict[str, Any]]:
    tokens = getattr(settings, "oauth_tokens", None) or {}
    entry = tokens.get(PROVIDER) if isinstance(tokens, Mapping) else None
    return dict(entry) if isinstance(entry, Mapping) and entry.get("access_token") else None


def shared_credentials_path(env: Mapping[str, str]) -> Path:
    override = (env.get(SHARED_CREDENTIALS_FILE_ENV) or "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".aws" / "credentials"


def _shared_profile(env: Mapping[str, str]) -> tuple[Optional[dict[str, str]], bool]:
    path = shared_credentials_path(env)
    if not path.is_file():
        return None, False
    parser = configparser.ConfigParser(interpolation=None, strict=False)
    try:
        parser.read(path, encoding="utf-8")
    except (OSError, configparser.Error):
        return None, False
    profile = (env.get(PROFILE_ENV) or "").strip() or "default"
    if not parser.has_section(profile):
        return None, False
    return {key: value.strip() for key, value in parser.items(profile)}, True


def has_shared_profile(env: Mapping[str, str]) -> bool:
    _, present = _shared_profile(env)
    return present


def load_shared_credentials(env: Mapping[str, str]) -> Optional[BedrockCredentials]:
    """Static keys from the shared credentials file; ``None`` when the file or profile is absent."""
    section, present = _shared_profile(env)
    if not present or section is None:
        return None
    access_key = section.get("aws_access_key_id")
    secret_key = section.get("aws_secret_access_key")
    if access_key and secret_key:
        return BedrockCredentials(
            access_key=access_key,
            secret_key=secret_key,
            session_token=section.get("aws_session_token") or None,
        )
    unsupported = sorted(key for key in _UNSUPPORTED_PROFILE_KEYS if key in section)
    if unsupported:
        raise UnsupportedCredentialMethodError(
            f"The AWS profile '{(env.get(PROFILE_ENV) or 'default').strip()}' uses {', '.join(unsupported)}, which "
            "Kolega Code cannot evaluate. Run /login bedrock to sign in with IAM Identity Center, export "
            f"{ACCESS_KEY_ENV}/{SECRET_KEY_ENV}, or set a Bedrock API key ({API_KEY_ENV})."
        )
    return None


def auth_kind(env: Mapping[str, str], settings: Any = None) -> Optional[str]:
    """How a Bedrock request would authenticate, or ``None`` when nothing is configured."""
    if any((env.get(name) or "").strip() for name in (API_KEY_ENV, *API_KEY_ALIASES)) or stored_api_key(settings):
        return AUTH_API_KEY
    if stored_sso_tokens(settings):
        return AUTH_SSO
    if (env.get(ACCESS_KEY_ENV) or "").strip() and (env.get(SECRET_KEY_ENV) or "").strip():
        return AUTH_ENV
    if has_shared_profile(env):
        return AUTH_PROFILE
    return None


def environment_credentials(env: Mapping[str, str]) -> Optional[BedrockCredentials]:
    access_key = (env.get(ACCESS_KEY_ENV) or "").strip()
    secret_key = (env.get(SECRET_KEY_ENV) or "").strip()
    if not access_key or not secret_key:
        return None
    return BedrockCredentials(
        access_key=access_key,
        secret_key=secret_key,
        session_token=(env.get(SESSION_TOKEN_ENV) or "").strip() or None,
    )


def environ() -> Mapping[str, str]:
    return os.environ
