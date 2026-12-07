"""Amazon Bedrock "Sign in with AWS": IAM Identity Center OIDC device-code grant.

Registers a public OIDC client, drives the device-authorization flow against the
AWS access portal, and exchanges the resulting access token for short-lived role
credentials. Persistence is injected as a callback so the module stays free of
CLI/settings imports.
"""

from __future__ import annotations

import asyncio
import re
import time
import webbrowser
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Awaitable, Callable
from urllib.parse import urlparse

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    import httpx

# Key for the stored tokens in settings (distinct from the static-API-key providers).
PROVIDER_KEY = "bedrock"
CLIENT_NAME = "Kolega Code"

# Refresh the access token this many seconds before it expires.
REFRESH_LEEWAY_SECONDS = 300
# Re-exchange role credentials this many seconds before they expire.
CREDENTIAL_LEEWAY_SECONDS = 300

DEVICE_GRANT = "urn:ietf:params:oauth:grant-type:device_code"
REFRESH_GRANT = "refresh_token"
SSO_SCOPE = "sso:account:access"
SSO_BEARER_HEADER = "x-amz-sso_bearer_token"

HTTP_TIMEOUT_SECONDS = 30.0
DEFAULT_POLL_INTERVAL_SECONDS = 5.0
DEVICE_CODE_DEFAULT_TTL_SECONDS = 600.0
SLOW_DOWN_EXTRA_SECONDS = 5.0
PORTAL_PAGE_SIZE = 100
TRANSIENT_RETRY_DELAY_SECONDS = 1.0
FAILURE_EXCERPT_CHARS = 300

_SSO_REGION_PATTERN = re.compile(r"[a-z]{2}(-gov)?-[a-z]+-\d")
_PORTAL_REGION_HEADER_PATTERN = re.compile(
    r"(?:portal\.sso|sso-portal)\.([a-z]{2}(?:-gov)?-[a-z]+-\d)\.amazonaws\.com(?:\.cn)?",
    re.IGNORECASE,
)
_PORTAL_PROBE_TIMEOUT_SECONDS = 5.0


class AwsSsoError(RuntimeError):
    """Base error for the AWS SSO flow (OIDC endpoints, portal API, transport)."""


class SignInAgainError(AwsSsoError):
    """Raised when the refresh token, client secret or session is no longer valid."""


class SsoLoginError(AwsSsoError):
    """Raised when the interactive device-authorization login fails or is denied."""


class AwsCredentialsError(AwsSsoError):
    """Raised when the access token cannot be exchanged for role credentials."""


def oidc_base_url(sso_region: str) -> str:
    """OIDC endpoint host for an SSO region."""
    return f"https://oidc.{sso_region}.amazonaws.com"


def portal_base_url(sso_region: str) -> str:
    """AWS access portal host for an SSO region."""
    return f"https://portal.sso.{sso_region}.amazonaws.com"


def normalize_sso_region(value: str | None) -> str | None:
    """Lowercase/strip an SSO region, or None when it is not shaped like an AWS region."""
    candidate = value.strip().lower() if value else ""
    return candidate if _SSO_REGION_PATTERN.fullmatch(candidate) else None


class AwsSsoTokens(BaseModel):
    """Persisted "Sign in with AWS" credentials for a single account/role."""

    start_url: str
    sso_region: str
    client_id: str
    client_secret: str
    client_secret_expires_at: float = Field(
        description="Unix epoch seconds at which the OIDC client registration expires"
    )
    access_token: str
    refresh_token: str
    access_expires_at: float = Field(description="Unix epoch seconds at which access_token expires")
    account_id: str
    account_name: str | None = None
    role_name: str

    def is_expired(self, leeway: float = REFRESH_LEEWAY_SECONDS, now: float | None = None) -> bool:
        """True when the access token is within ``leeway`` seconds of expiry."""
        current = time.time() if now is None else now
        return current >= (self.access_expires_at - leeway)

    @classmethod
    def from_token_response(
        cls,
        payload: dict[str, Any],
        *,
        previous: AwsSsoTokens | None = None,
        now: float | None = None,
    ) -> AwsSsoTokens:
        """Build tokens from a CreateToken response, carrying client/account context from ``previous``.

        A token response never carries the client registration or the selected
        account/role, so those come from ``previous``; a missing ``refreshToken``
        also keeps the previous one.
        """
        if not payload.get("accessToken"):
            raise AwsSsoError("AWS token response did not include accessToken.")
        issued_at = time.time() if now is None else now
        expires_in = float(payload.get("expiresIn", 0) or 0)
        return cls(
            start_url=previous.start_url if previous else "",
            sso_region=previous.sso_region if previous else "",
            client_id=previous.client_id if previous else "",
            client_secret=previous.client_secret if previous else "",
            client_secret_expires_at=previous.client_secret_expires_at if previous else 0.0,
            access_token=str(payload["accessToken"]),
            refresh_token=str(payload.get("refreshToken") or (previous.refresh_token if previous else "")),
            access_expires_at=issued_at + expires_in
            if expires_in
            else (previous.access_expires_at if previous else issued_at),
            account_id=previous.account_id if previous else "",
            account_name=previous.account_name if previous else None,
            role_name=previous.role_name if previous else "",
        )


@dataclass(frozen=True, slots=True)
class AwsCredentials:
    access_key: str
    secret_key: str
    session_token: str | None
    expiration: float  # unix epoch seconds


@dataclass(frozen=True, slots=True)
class SsoAccountRole:
    account_id: str
    account_name: str | None
    role_name: str


@dataclass(frozen=True, slots=True)
class _ClientRegistration:
    client_id: str
    client_secret: str
    client_secret_expires_at: float


def _failure_detail(status: int, payload: dict[str, Any] | None, text: str) -> str:
    detail = ""
    if payload:
        error = str(payload.get("error") or "")
        description = str(payload.get("error_description") or "")
        detail = ": ".join(part for part in (error, description) if part)
    if not detail:
        detail = " ".join(text.split())[:FAILURE_EXCERPT_CHARS] or "(empty body)"
    return f"HTTP {status} {detail}"


async def _send(
    client: httpx.AsyncClient | None,
    method: str,
    url: str,
    *,
    error_cls: type[AwsSsoError],
    json_body: dict[str, Any] | None = None,
    params: dict[str, str | int] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any] | None, str]:
    # This module is imported on every CLI start, so httpx (h11/SSL setup) must only
    # load once an AWS request actually runs.
    import httpx

    try:
        if client is None:
            async with httpx.AsyncClient(timeout=HTTP_TIMEOUT_SECONDS) as owned:
                response = await owned.request(method, url, json=json_body, params=params, headers=headers)
        else:
            response = await client.request(method, url, json=json_body, params=params, headers=headers)
    except httpx.HTTPError as exc:
        raise error_cls(f"{method} {url} request failed: {exc}") from exc
    try:
        payload = response.json()
    except ValueError:
        payload = None
    return response.status_code, payload if isinstance(payload, dict) else None, response.text


async def _register_client(client: httpx.AsyncClient | None, oidc_base: str) -> _ClientRegistration:
    body = {
        "clientName": CLIENT_NAME,
        "clientType": "public",
        "grantTypes": [DEVICE_GRANT, REFRESH_GRANT],
        "scopes": [SSO_SCOPE],
    }
    status, payload, text = await _send(
        client, "POST", f"{oidc_base}/client/register", error_cls=SsoLoginError, json_body=body
    )
    if status != 200:
        raise SsoLoginError(f"AWS client registration failed ({_failure_detail(status, payload, text)}).")
    registration = payload or {}
    client_id = str(registration.get("clientId") or "")
    client_secret = str(registration.get("clientSecret") or "")
    expires_at = registration.get("clientSecretExpiresAt")
    if not client_id or not client_secret or expires_at is None:
        raise SsoLoginError("AWS client registration response was incomplete.")
    return _ClientRegistration(client_id, client_secret, float(expires_at))


async def detect_portal_region(start_url: str, *, http_client: httpx.AsyncClient | None = None) -> str | None:
    """Best-effort detection of an AWS access portal's home region from its response headers."""
    parsed = urlparse(start_url.strip())
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or not (host.endswith(".awsapps.com") or host.endswith(".awsapps.cn")):
        return None
    import httpx

    try:
        if http_client is None:
            async with httpx.AsyncClient(timeout=_PORTAL_PROBE_TIMEOUT_SECONDS, follow_redirects=False) as owned:
                response = await owned.head(start_url.strip())
        else:
            response = await http_client.head(start_url.strip(), follow_redirects=False)
    except httpx.HTTPError:
        return None
    for header in ("link", "content-security-policy"):
        value = response.headers.get(header)
        if not value:
            continue
        match = _PORTAL_REGION_HEADER_PATTERN.search(value)
        if match:
            region = normalize_sso_region(match.group(1))
            if region is not None:
                return region
    return None


async def _start_device_authorization(
    client: httpx.AsyncClient | None,
    oidc_base: str,
    registration: _ClientRegistration,
    start_url: str,
    *,
    sso_region: str,
) -> dict[str, Any]:
    body = {"clientId": registration.client_id, "clientSecret": registration.client_secret, "startUrl": start_url}
    status, payload, text = await _send(
        client, "POST", f"{oidc_base}/device_authorization", error_cls=SsoLoginError, json_body=body
    )
    if status != 200:
        detail = _failure_detail(status, payload, text)
        if status == 400 and (payload or {}).get("error") == "invalid_request":
            detected = await detect_portal_region(start_url, http_client=client)
            if detected is not None and detected != sso_region:
                raise SsoLoginError(
                    f"AWS device authorization failed ({detail}). "
                    f"This access portal is in '{detected}', not '{sso_region}' — "
                    f"use '{detected}' as the Identity Center region."
                )
        raise SsoLoginError(f"AWS device authorization failed ({detail}).")
    return payload or {}


async def _create_token(
    client: httpx.AsyncClient | None,
    oidc_base: str,
    client_id: str,
    client_secret: str,
    grant_fields: dict[str, Any],
    *,
    error_cls: type[AwsSsoError],
) -> tuple[int, dict[str, Any] | None, str]:
    body = {"clientId": client_id, "clientSecret": client_secret, **grant_fields}
    return await _send(client, "POST", f"{oidc_base}/token", error_cls=error_cls, json_body=body)


async def _poll_for_token(
    client: httpx.AsyncClient | None,
    oidc_base: str,
    registration: _ClientRegistration,
    device_code: str,
    *,
    interval: float,
    expires_in: float,
    sleep: Callable[[float], Awaitable[None]],
) -> dict[str, Any]:
    waited = 0.0
    while True:
        await sleep(interval)
        waited += interval
        status, payload, text = await _create_token(
            client,
            oidc_base,
            registration.client_id,
            registration.client_secret,
            {"grantType": DEVICE_GRANT, "deviceCode": device_code},
            error_cls=SsoLoginError,
        )
        if status == 200:
            return payload or {}
        error = (payload or {}).get("error")
        if error in ("authorization_pending", "slow_down"):
            if waited >= expires_in:
                raise SsoLoginError("Timed out waiting for the AWS sign-in to be approved; try again.")
            if error == "slow_down":
                interval += SLOW_DOWN_EXTRA_SECONDS
            continue
        if error == "expired_token":
            raise SsoLoginError("The AWS sign-in code expired before it was approved; try again.")
        if error == "access_denied":
            raise SsoLoginError("The AWS sign-in was denied.")
        raise SsoLoginError(f"AWS device authorization failed ({_failure_detail(status, payload, text)}).")


async def _paginated_list(
    client: httpx.AsyncClient | None,
    portal_base: str,
    path: str,
    *,
    access_token: str,
    list_key: str,
    extra_params: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    params: dict[str, str | int] = {**(extra_params or {}), "max_result": PORTAL_PAGE_SIZE}
    items: list[dict[str, Any]] = []
    seen_tokens: set[str] = set()
    while True:
        status, payload, text = await _send(
            client,
            "GET",
            f"{portal_base}{path}",
            error_cls=SsoLoginError,
            params=params,
            headers={SSO_BEARER_HEADER: access_token},
        )
        if status != 200:
            raise SsoLoginError(f"AWS portal {path} request failed ({_failure_detail(status, payload, text)}).")
        page = payload or {}
        items.extend(item for item in page.get(list_key) or [] if isinstance(item, dict))
        raw_token = page.get("nextToken")
        next_token = str(raw_token) if raw_token else None
        # A repeated cursor means the portal is looping; stop instead of fetching forever.
        if next_token is None or next_token in seen_tokens:
            return items
        seen_tokens.add(next_token)
        params["next_token"] = next_token


async def _list_account_roles(
    client: httpx.AsyncClient | None, portal_base: str, access_token: str
) -> list[SsoAccountRole]:
    pairs: list[SsoAccountRole] = []
    accounts = await _paginated_list(
        client, portal_base, "/assignment/accounts", access_token=access_token, list_key="accountList"
    )
    for account in accounts:
        account_id = str(account.get("accountId") or "")
        if not account_id:
            continue
        raw_name = account.get("accountName")
        account_name = str(raw_name) if raw_name else None
        roles = await _paginated_list(
            client,
            portal_base,
            "/assignment/roles",
            access_token=access_token,
            extra_params={"account_id": account_id},
            list_key="roleList",
        )
        pairs.extend(
            SsoAccountRole(account_id, account_name, str(role["roleName"])) for role in roles if role.get("roleName")
        )
    return pairs


def _describe_pair(role: SsoAccountRole) -> str:
    label = f"{role.account_id}/{role.role_name}"
    return f"{label} ({role.account_name})" if role.account_name else label


async def _choose_account_role(
    pairs: list[SsoAccountRole], select_account_role: Callable[[list[SsoAccountRole]], Awaitable[SsoAccountRole]] | None
) -> SsoAccountRole:
    if not pairs:
        raise SsoLoginError("No AWS accounts or roles are assigned to you in this access portal.")
    if len(pairs) == 1:
        return pairs[0]
    if select_account_role is None:
        options = ", ".join(_describe_pair(pair) for pair in pairs)
        raise SsoLoginError(f"Several AWS account roles are available ({options}); choose one when signing in.")
    return await select_account_role(pairs)


async def _device_code_login(
    client: httpx.AsyncClient | None,
    start_url: str,
    sso_region: str,
    *,
    on_url: Callable[[str], None],
    on_user_code: Callable[[str], None],
    select_account_role: Callable[[list[SsoAccountRole]], Awaitable[SsoAccountRole]] | None,
    sleep: Callable[[float], Awaitable[None]],
    open_browser: Callable[[str], object] | None,
) -> AwsSsoTokens:
    oidc_base = oidc_base_url(sso_region)
    registration = await _register_client(client, oidc_base)
    device = await _start_device_authorization(client, oidc_base, registration, start_url, sso_region=sso_region)
    verification_url = str(device.get("verificationUriComplete") or device.get("verificationUri") or "")
    device_code = str(device.get("deviceCode") or "")
    if not verification_url or not device_code:
        raise SsoLoginError("AWS device authorization response was incomplete.")
    on_url(verification_url)
    on_user_code(str(device.get("userCode") or ""))
    if open_browser is not None:
        try:
            open_browser(verification_url)
        except Exception:  # pragma: no cover - headless / no browser
            pass
    payload = await _poll_for_token(
        client,
        oidc_base,
        registration,
        device_code,
        interval=float(device.get("interval") or DEFAULT_POLL_INTERVAL_SECONDS),
        expires_in=float(device.get("expiresIn") or DEVICE_CODE_DEFAULT_TTL_SECONDS),
        sleep=sleep,
    )
    access_token = str(payload.get("accessToken") or "")
    if not access_token:
        raise SsoLoginError("AWS token response did not include accessToken.")
    pairs = await _list_account_roles(client, portal_base_url(sso_region), access_token)
    selected = await _choose_account_role(pairs, select_account_role)
    return AwsSsoTokens(
        start_url=start_url,
        sso_region=sso_region,
        client_id=registration.client_id,
        client_secret=registration.client_secret,
        client_secret_expires_at=registration.client_secret_expires_at,
        access_token=access_token,
        refresh_token=str(payload.get("refreshToken") or ""),
        access_expires_at=time.time() + float(payload.get("expiresIn") or 0),
        account_id=selected.account_id,
        account_name=selected.account_name,
        role_name=selected.role_name,
    )


def _open_system_browser(url: str) -> object:
    return webbrowser.open(url)


async def run_sso_login_flow(
    start_url: str,
    sso_region: str,
    *,
    on_url: Callable[[str], None],
    on_user_code: Callable[[str], None],
    select_account_role: Callable[[list[SsoAccountRole]], Awaitable[SsoAccountRole]] | None = None,
    http_client: httpx.AsyncClient | None = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    open_browser: Callable[[str], object] | None = _open_system_browser,
) -> AwsSsoTokens:
    """Run the device-authorization login and return tokens for the chosen account/role.

    ``on_url`` / ``on_user_code`` receive the verification URL and user code so the
    caller can display them; ``open_browser=None`` skips opening the system browser.
    Exactly one assigned (account, role) pair is picked automatically; otherwise
    ``select_account_role`` must choose or the flow fails.
    """
    region = normalize_sso_region(sso_region)
    if region is None:
        raise SsoLoginError(f"{sso_region!r} is not a valid AWS SSO region (expected e.g. 'us-east-1').")
    url = start_url.strip()
    if not url:
        raise SsoLoginError("The AWS access portal start URL must not be empty.")
    import httpx

    owns_client = http_client is None
    client = http_client if http_client is not None else httpx.AsyncClient(timeout=HTTP_TIMEOUT_SECONDS)
    try:
        return await _device_code_login(
            client,
            url,
            region,
            on_url=on_url,
            on_user_code=on_user_code,
            select_account_role=select_account_role,
            sleep=sleep,
            open_browser=open_browser,
        )
    finally:
        if owns_client:
            await client.aclose()


def _credentials_current(credentials: AwsCredentials, now: float | None = None) -> bool:
    current = time.time() if now is None else now
    return current < (credentials.expiration - CREDENTIAL_LEEWAY_SECONDS)


def _parse_role_credentials(payload: dict[str, Any] | None) -> AwsCredentials:
    body = (payload or {}).get("roleCredentials")
    if not isinstance(body, dict):
        raise AwsCredentialsError("AWS role credentials response did not include roleCredentials.")
    access_key = str(body.get("accessKeyId") or "")
    secret_key = str(body.get("secretAccessKey") or "")
    expiration = body.get("expiration")
    if not access_key or not secret_key or expiration is None:
        raise AwsCredentialsError("AWS role credentials response was incomplete.")
    raw_session = body.get("sessionToken")
    return AwsCredentials(
        access_key=access_key,
        secret_key=secret_key,
        session_token=str(raw_session) if raw_session else None,
        expiration=float(expiration) / 1000.0,  # the portal reports epoch milliseconds
    )


PersistCallback = Callable[[AwsSsoTokens], None]


class AwsSsoCredentialManager:
    """Holds the current tokens, refreshes them near expiry and exchanges them for role credentials.

    ``access_token()`` returns a bearer token for the portal API; ``credentials()``
    returns cached role credentials until ``CREDENTIAL_LEEWAY_SECONDS`` before they
    expire. Refreshed tokens are pushed to the injected ``persist`` callback.
    """

    def __init__(
        self,
        tokens: AwsSsoTokens,
        *,
        persist: PersistCallback | None = None,
        http_client: httpx.AsyncClient | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._tokens = tokens
        self._persist = persist
        self._http_client = http_client
        self._sleep = sleep
        self._lock = asyncio.Lock()
        self._credentials: AwsCredentials | None = None

    @property
    def tokens(self) -> AwsSsoTokens:
        return self._tokens

    async def access_token(self) -> str:
        """Return the portal bearer token, refreshing when within the leeway."""
        if self._tokens.is_expired():
            await self._refresh(force=False)
        return self._tokens.access_token

    async def credentials(self) -> AwsCredentials:
        """Return role credentials for the selected account/role, re-exchanging when stale."""
        async with self._lock:
            cached = self._credentials
            if cached is not None and _credentials_current(cached):
                return cached
            self._credentials = await self._load_credentials_locked()
            return self._credentials

    def invalidate(self) -> None:
        """Drop cached role credentials so the next call re-exchanges."""
        self._credentials = None

    async def _refresh(self, *, force: bool) -> None:
        async with self._lock:
            # Another coroutine may have refreshed while we waited for the lock.
            await self._refresh_locked(force=force)

    async def _refresh_locked(self, *, force: bool) -> None:
        tokens = self._tokens
        if not force and not tokens.is_expired():
            return
        if time.time() >= tokens.client_secret_expires_at:
            raise SignInAgainError("The AWS sign-in client registration expired; sign in again.")
        if not tokens.refresh_token:
            raise SignInAgainError("The AWS sign-in session expired and has no refresh token; sign in again.")
        status, payload, text = await _create_token(
            self._http_client,
            oidc_base_url(tokens.sso_region),
            tokens.client_id,
            tokens.client_secret,
            {"grantType": REFRESH_GRANT, "refreshToken": tokens.refresh_token},
            error_cls=AwsSsoError,
        )
        if status != 200:
            error = (payload or {}).get("error")
            if status == 401 or error in ("invalid_client", "invalid_grant"):
                raise SignInAgainError(
                    f"AWS sign-in is no longer valid ({_failure_detail(status, payload, text)}); sign in again."
                )
            raise AwsSsoError(f"AWS token refresh failed ({_failure_detail(status, payload, text)}).")
        refreshed = AwsSsoTokens.from_token_response(payload or {}, previous=tokens)
        self._tokens = refreshed
        if self._persist is not None:
            self._persist(refreshed)

    async def _load_credentials_locked(self) -> AwsCredentials:
        await self._refresh_locked(force=False)
        retried = False
        while True:
            tokens = self._tokens
            status, payload, text = await _send(
                self._http_client,
                "GET",
                f"{portal_base_url(tokens.sso_region)}/federation/credentials",
                error_cls=AwsCredentialsError,
                params={"account_id": tokens.account_id, "role_name": tokens.role_name},
                headers={SSO_BEARER_HEADER: tokens.access_token},
            )
            if status == 200:
                return _parse_role_credentials(payload)
            if status == 401:
                if retried:
                    raise SignInAgainError("AWS rejected the sign-in session; sign in again.")
                # The portal rejected a token our clock still considers valid (clock skew or
                # early revocation): force a refresh and try exactly once more.
                retried = True
                await self._refresh_locked(force=True)
            elif (status == 429 or status >= 500) and not retried:
                retried = True
                await self._sleep(TRANSIENT_RETRY_DELAY_SECONDS)
            else:
                raise AwsCredentialsError(
                    f"Could not get AWS role credentials ({_failure_detail(status, payload, text)})."
                )
