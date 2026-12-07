import asyncio
import json
import time
from typing import Any

import httpx
import pytest

from kolega_code.auth import aws_sso
from kolega_code.auth.aws_sso import (
    REFRESH_LEEWAY_SECONDS,
    AwsCredentials,
    AwsCredentialsError,
    AwsSsoCredentialManager,
    AwsSsoError,
    AwsSsoTokens,
    SsoAccountRole,
    SignInAgainError,
    SsoLoginError,
)

START_URL = "https://example.awsapps.com/start"
SSO_REGION = "us-east-1"
OIDC_HOST = "oidc.us-east-1.amazonaws.com"
PORTAL_HOST = "portal.sso.us-east-1.amazonaws.com"
VERIFY_URI = "https://device.sso.us-east-1.amazonaws.com/"
VERIFY_URL_COMPLETE = "https://device.sso.us-east-1.amazonaws.com/?user_code=ABCD-EFGH"
DEVICE_GRANT = "urn:ietf:params:oauth:grant-type:device_code"
PENDING = (400, {"error": "authorization_pending", "error_description": "pending"})


def token_body(access_token: str = "fake-access-token", **overrides: Any) -> dict[str, Any]:
    return {
        "accessToken": access_token,
        "refreshToken": "fake-refresh-token",
        "expiresIn": 28800,
        "tokenType": "Bearer",
        **overrides,
    }


def creds_body(expires_in: float = 3600) -> dict[str, Any]:
    return {
        "roleCredentials": {
            "accessKeyId": "fake-access-key",
            "secretAccessKey": "fake-secret-key",
            "sessionToken": "fake-session-token",
            "expiration": int((time.time() + expires_in) * 1000),
        }
    }


def make_tokens(**overrides: Any) -> AwsSsoTokens:
    defaults: dict[str, Any] = {
        "start_url": START_URL,
        "sso_region": SSO_REGION,
        "client_id": "fake-client-id",
        "client_secret": "fake-client-secret",
        "client_secret_expires_at": time.time() + 90 * 86400,
        "access_token": "fake-access-token",
        "refresh_token": "fake-refresh-token",
        "access_expires_at": time.time() + 28800,
        "account_id": "111111111111",
        "account_name": "Prod",
        "role_name": "AdministratorAccess",
    }
    return AwsSsoTokens(**{**defaults, **overrides})


def noop(_value: str) -> None:
    pass


class FakeSleep:
    def __init__(self) -> None:
        self.calls: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)


class FakeAws:
    """Routes by host/path like the real OIDC + portal endpoints and records every request."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.register_status: int = 200
        self.register_body: dict[str, Any] = {
            "clientId": "fake-client-id",
            "clientSecret": "fake-client-secret",
            "clientIdIssuedAt": 1_700_000_000,
            "clientSecretExpiresAt": 1_900_000_000,
        }
        self.device_status: int = 200
        self.device_body: dict[str, Any] = {
            "deviceCode": "fake-device-code",
            "userCode": "ABCD-EFGH",
            "verificationUri": VERIFY_URI,
            "verificationUriComplete": VERIFY_URL_COMPLETE,
            "expiresIn": 600,
            "interval": 5,
        }
        self.poll_responses: list[tuple[int, dict[str, Any]]] = [PENDING, (200, token_body())]
        self.refresh_responses: list[tuple[int, dict[str, Any]]] = [
            (200, token_body("fake-refreshed-access-token", refreshToken="fake-refreshed-refresh-token"))
        ]
        self.accounts_pages: list[dict[str, Any]] = [
            {
                "accountList": [
                    {"accountId": "111111111111", "accountName": "Prod", "emailAddress": "user@example.com"}
                ],
                "nextToken": "page-1",
            },
            {
                "accountList": [
                    {"accountId": "222222222222", "accountName": "Sandbox", "emailAddress": "user@example.com"}
                ]
            },
        ]
        self.roles_pages: dict[str, list[dict[str, Any]]] = {
            "111111111111": [
                {"roleList": [{"accountId": "111111111111", "roleName": "AdministratorAccess"}], "nextToken": "page-1"},
                {"roleList": [{"accountId": "111111111111", "roleName": "DeployAccess"}]},
            ],
            "222222222222": [{"roleList": [{"accountId": "222222222222", "roleName": "ReadOnlyAccess"}]}],
        }
        self.credentials_responses: list[tuple[int, Any]] = [(200, creds_body())]

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if path == "/client/register":
            return httpx.Response(self.register_status, json=self.register_body)
        if path == "/device_authorization":
            return httpx.Response(self.device_status, json=self.device_body)
        if path == "/token":
            grant = json.loads(request.content).get("grantType")
            queue = self.poll_responses if grant == DEVICE_GRANT else self.refresh_responses
            if not queue:
                raise AssertionError(f"unexpected /token request (grant {grant})")
            status, body = queue.pop(0)
            return httpx.Response(status, json=body)
        if path == "/assignment/accounts":
            return self.page(self.accounts_pages, request.url.params.get("next_token"))
        if path == "/assignment/roles":
            return self.page(self.roles_pages[request.url.params["account_id"]], request.url.params.get("next_token"))
        if path == "/federation/credentials":
            if not self.credentials_responses:
                raise AssertionError("unexpected /federation/credentials request")
            status, body = self.credentials_responses.pop(0)
            return httpx.Response(status, json=body) if isinstance(body, dict) else httpx.Response(status, text=body)
        raise AssertionError(f"unexpected request {request.url.host}{path}")

    def page(self, pages: list[dict[str, Any]], next_token: str | None) -> httpx.Response:
        index = int(next_token.split("-")[1]) if next_token else 0
        if index >= len(pages):
            raise AssertionError("pagination ran past the last page")
        return httpx.Response(200, json=pages[index])

    def requests_to(self, path: str) -> list[httpx.Request]:
        return [request for request in self.requests if request.url.path == path]

    def trail(self) -> list[tuple[str, str]]:
        return [(request.url.host, request.url.path) for request in self.requests]


async def pick_first(roles: list[SsoAccountRole]) -> SsoAccountRole:
    return roles[0]


async def run_login(
    fake: FakeAws,
    *,
    start_url: str = START_URL,
    sso_region: str = SSO_REGION,
    sleep: FakeSleep | None = None,
    **overrides: Any,
) -> tuple[AwsSsoTokens, dict[str, Any], FakeSleep]:
    captured: dict[str, Any] = {"urls": [], "codes": [], "browser": []}
    sleep = sleep if sleep is not None else FakeSleep()
    kwargs: dict[str, Any] = {"select_account_role": pick_first, "open_browser": captured["browser"].append}
    kwargs.update(overrides)
    async with httpx.AsyncClient(transport=httpx.MockTransport(fake.handler)) as client:
        tokens = await aws_sso.run_sso_login_flow(
            start_url,
            sso_region,
            on_url=captured["urls"].append,
            on_user_code=captured["codes"].append,
            http_client=client,
            sleep=sleep,
            **kwargs,
        )
    return tokens, captured, sleep


# --- helpers / model -------------------------------------------------------


def test_normalize_sso_region() -> None:
    assert aws_sso.normalize_sso_region("US-East-1") == "us-east-1"
    assert aws_sso.normalize_sso_region("  us-gov-west-1 ") == "us-gov-west-1"
    assert aws_sso.normalize_sso_region("eu-south-2") == "eu-south-2"
    assert aws_sso.normalize_sso_region("cn-northwest-1") == "cn-northwest-1"
    assert aws_sso.normalize_sso_region("us-east-1\n") == "us-east-1"  # stripped before matching
    for bad in ("", "   ", None, "us-east-1-", "US_EAST_1", "east-1", "us-east-12", "us-east-1/x", "us-east-1 x"):
        assert aws_sso.normalize_sso_region(bad) is None, bad


def test_base_urls_and_constants() -> None:
    assert aws_sso.oidc_base_url("us-east-1") == "https://oidc.us-east-1.amazonaws.com"
    assert aws_sso.portal_base_url("eu-west-1") == "https://portal.sso.eu-west-1.amazonaws.com"
    assert aws_sso.PROVIDER_KEY == "bedrock"
    assert aws_sso.CLIENT_NAME == "Kolega Code"
    assert aws_sso.DEVICE_GRANT == "urn:ietf:params:oauth:grant-type:device_code"
    assert aws_sso.REFRESH_GRANT == "refresh_token"
    assert aws_sso.SSO_SCOPE == "sso:account:access"
    assert REFRESH_LEEWAY_SECONDS == 300
    assert aws_sso.CREDENTIAL_LEEWAY_SECONDS == 300


def test_exception_hierarchy() -> None:
    for exc in (SignInAgainError, SsoLoginError, AwsCredentialsError):
        assert issubclass(exc, AwsSsoError)
    assert issubclass(AwsSsoError, RuntimeError)


def test_is_expired_respects_leeway() -> None:
    tokens = make_tokens(access_expires_at=1000.0)
    assert not tokens.is_expired(leeway=300, now=699.0)
    assert tokens.is_expired(leeway=300, now=700.0)
    assert tokens.is_expired(leeway=0, now=1000.0)
    assert tokens.is_expired(now=700.0)  # default leeway is REFRESH_LEEWAY_SECONDS


def test_from_token_response_keeps_previous_refresh_token_and_context() -> None:
    previous = make_tokens()
    payload = {"accessToken": "rotated-access-token", "expiresIn": 60}
    tokens = AwsSsoTokens.from_token_response(payload, previous=previous, now=1000.0)
    assert tokens.access_token == "rotated-access-token"
    assert tokens.refresh_token == "fake-refresh-token"
    assert tokens.access_expires_at == 1060.0
    assert tokens.model_dump(exclude={"access_token", "access_expires_at"}) == previous.model_dump(
        exclude={"access_token", "access_expires_at"}
    )


def test_from_token_response_rotates_refresh_token_and_missing_expires_in() -> None:
    previous = make_tokens(access_expires_at=5000.0)
    payload = {"accessToken": "rotated", "refreshToken": "rotated-refresh", "expiresIn": 0}
    tokens = AwsSsoTokens.from_token_response(payload, previous=previous, now=1000.0)
    assert tokens.refresh_token == "rotated-refresh"
    assert tokens.access_expires_at == 5000.0  # no expiresIn -> keep the previous deadline


def test_from_token_response_without_previous() -> None:
    tokens = AwsSsoTokens.from_token_response({"accessToken": "a", "refreshToken": "r", "expiresIn": 60}, now=0.0)
    assert (tokens.access_token, tokens.refresh_token, tokens.access_expires_at) == ("a", "r", 60.0)
    assert AwsSsoTokens.from_token_response({"accessToken": "a"}, now=5.0).access_expires_at == 5.0
    with pytest.raises(AwsSsoError, match="accessToken"):
        AwsSsoTokens.from_token_response({"expiresIn": 60}, now=0.0)


def test_tokens_model_round_trip() -> None:
    tokens = make_tokens()
    assert AwsSsoTokens.model_validate(tokens.model_dump()) == tokens
    assert AwsSsoTokens.model_validate(json.loads(tokens.model_dump_json())) == tokens


# --- run_sso_login_flow ----------------------------------------------------


@pytest.mark.asyncio
async def test_login_happy_path_with_selector() -> None:
    fake = FakeAws()
    offered: list[list[SsoAccountRole]] = []

    async def select(roles: list[SsoAccountRole]) -> SsoAccountRole:
        offered.append(roles)
        return SsoAccountRole("222222222222", "Sandbox", "ReadOnlyAccess")

    tokens, _, sleep = await run_login(fake, select_account_role=select)

    assert offered == [
        [
            SsoAccountRole("111111111111", "Prod", "AdministratorAccess"),
            SsoAccountRole("111111111111", "Prod", "DeployAccess"),
            SsoAccountRole("222222222222", "Sandbox", "ReadOnlyAccess"),
        ]
    ]
    assert tokens.start_url == START_URL
    assert tokens.sso_region == "us-east-1"
    assert tokens.client_id == "fake-client-id"
    assert tokens.client_secret == "fake-client-secret"
    assert tokens.client_secret_expires_at == 1_900_000_000.0
    assert tokens.access_token == "fake-access-token"
    assert tokens.refresh_token == "fake-refresh-token"
    assert tokens.access_expires_at == pytest.approx(time.time() + 28800, abs=60)
    assert (tokens.account_id, tokens.account_name, tokens.role_name) == ("222222222222", "Sandbox", "ReadOnlyAccess")
    assert sleep.calls == [5, 5]  # one pending poll, then success
    assert fake.trail() == [
        (OIDC_HOST, "/client/register"),
        (OIDC_HOST, "/device_authorization"),
        (OIDC_HOST, "/token"),
        (OIDC_HOST, "/token"),
        (PORTAL_HOST, "/assignment/accounts"),
        (PORTAL_HOST, "/assignment/accounts"),
        (PORTAL_HOST, "/assignment/roles"),
        (PORTAL_HOST, "/assignment/roles"),
        (PORTAL_HOST, "/assignment/roles"),
    ]


@pytest.mark.asyncio
async def test_login_request_bodies_and_headers() -> None:
    fake = FakeAws()
    await run_login(fake)

    register, device, *token_requests = [r for r in fake.requests if r.url.host == OIDC_HOST]
    assert json.loads(register.content) == {
        "clientName": "Kolega Code",
        "clientType": "public",
        "grantTypes": ["urn:ietf:params:oauth:grant-type:device_code", "refresh_token"],
        "scopes": ["sso:account:access"],
    }
    assert register.method == "POST" and register.headers["content-type"] == "application/json"
    assert json.loads(device.content) == {
        "clientId": "fake-client-id",
        "clientSecret": "fake-client-secret",
        "startUrl": START_URL,
    }
    assert device.method == "POST"
    for request in token_requests:
        assert json.loads(request.content) == {
            "clientId": "fake-client-id",
            "clientSecret": "fake-client-secret",
            "grantType": "urn:ietf:params:oauth:grant-type:device_code",
            "deviceCode": "fake-device-code",
        }

    portal_requests = [r for r in fake.requests if r.url.host == PORTAL_HOST]
    assert portal_requests and all(r.method == "GET" for r in portal_requests)
    assert all(r.headers["x-amz-sso_bearer_token"] == "fake-access-token" for r in portal_requests)

    accounts = fake.requests_to("/assignment/accounts")
    assert [dict(r.url.params) for r in accounts] == [
        {"max_result": "100"},
        {"max_result": "100", "next_token": "page-1"},
    ]

    roles = fake.requests_to("/assignment/roles")
    assert [dict(r.url.params) for r in roles] == [
        {"account_id": "111111111111", "max_result": "100"},
        {"account_id": "111111111111", "max_result": "100", "next_token": "page-1"},
        {"account_id": "222222222222", "max_result": "100"},
    ]


@pytest.mark.asyncio
async def test_login_publishes_url_and_code_and_opens_browser() -> None:
    _, captured, _ = await run_login(FakeAws())
    assert captured["urls"] == [VERIFY_URL_COMPLETE]
    assert captured["codes"] == ["ABCD-EFGH"]
    assert captured["browser"] == [VERIFY_URL_COMPLETE]


@pytest.mark.asyncio
async def test_login_without_browser_callback_skips_browser() -> None:
    _, captured, _ = await run_login(FakeAws(), open_browser=None)
    assert captured["urls"] == [VERIFY_URL_COMPLETE]
    assert captured["browser"] == []


@pytest.mark.asyncio
async def test_login_falls_back_to_verification_uri_and_survives_browser_failure() -> None:
    fake = FakeAws()
    fake.device_body = {**fake.device_body, "verificationUriComplete": ""}
    opened: list[str] = []

    def broken_browser(url: str) -> None:
        opened.append(url)
        raise OSError("no browser")

    tokens, captured, _ = await run_login(fake, open_browser=broken_browser)
    assert captured["urls"] == [VERIFY_URI]
    assert captured["codes"] == ["ABCD-EFGH"]
    assert opened == [VERIFY_URI]
    assert tokens.access_token == "fake-access-token"


@pytest.mark.asyncio
async def test_login_auto_picks_the_only_pair() -> None:
    fake = FakeAws()
    fake.accounts_pages = [{"accountList": [{"accountId": "111111111111", "accountName": "Prod"}]}]
    fake.roles_pages = {"111111111111": [{"roleList": [{"accountId": "111111111111", "roleName": "PowerUserAccess"}]}]}

    tokens, _, _ = await run_login(fake, select_account_role=None)

    assert (tokens.account_id, tokens.account_name, tokens.role_name) == ("111111111111", "Prod", "PowerUserAccess")


@pytest.mark.asyncio
async def test_login_multiple_pairs_without_selector_fails() -> None:
    fake = FakeAws()
    pattern = "Several AWS account roles.*111111111111/AdministratorAccess \\(Prod\\).*222222222222/ReadOnlyAccess \\(Sandbox\\)"
    with pytest.raises(SsoLoginError, match=pattern):
        await run_login(fake, select_account_role=None)
    assert fake.requests_to("/federation/credentials") == []


@pytest.mark.asyncio
async def test_login_without_assignments_fails() -> None:
    fake = FakeAws()
    fake.accounts_pages = [{"accountList": []}]
    with pytest.raises(SsoLoginError, match="No AWS accounts or roles"):
        await run_login(fake, select_account_role=None)


@pytest.mark.asyncio
async def test_login_skips_accounts_without_roles() -> None:
    fake = FakeAws()
    fake.accounts_pages = [
        {
            "accountList": [{"accountId": "", "accountName": "broken"}, {"accountId": "333333333333"}],
            "nextToken": "page-1",
        },
        {"accountList": [{"accountId": "111111111111", "accountName": "Prod"}]},
    ]
    fake.roles_pages = {
        "333333333333": [{"roleList": []}],
        "111111111111": [{"roleList": [{"accountId": "111111111111", "roleName": "AdministratorAccess"}]}],
    }

    tokens, _, _ = await run_login(fake, select_account_role=None)

    assert (tokens.account_id, tokens.account_name, tokens.role_name) == ("111111111111", "Prod", "AdministratorAccess")
    assert [r.url.params["account_id"] for r in fake.requests_to("/assignment/roles")] == [
        "333333333333",
        "111111111111",
    ]


@pytest.mark.asyncio
async def test_login_slow_down_increases_the_interval() -> None:
    fake = FakeAws()
    fake.poll_responses = [PENDING, (400, {"error": "slow_down"}), (200, token_body())]

    _, _, sleep = await run_login(fake)

    assert sleep.calls == [5, 5, 10]
    assert len(fake.requests_to("/token")) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "message"),
    [("expired_token", "expired"), ("access_denied", "denied")],
)
async def test_login_terminal_poll_errors_fail(error: str, message: str) -> None:
    fake = FakeAws()
    fake.poll_responses = [PENDING, (400, {"error": error, "error_description": "whatever"})]
    with pytest.raises(SsoLoginError, match=message):
        await run_login(fake)


@pytest.mark.asyncio
async def test_login_other_poll_error_includes_description() -> None:
    fake = FakeAws()
    fake.poll_responses = [(400, {"error": "invalid_request", "error_description": "device code is malformed"})]
    with pytest.raises(SsoLoginError, match="HTTP 400 invalid_request: device code is malformed") as excinfo:
        await run_login(fake)
    assert not isinstance(excinfo.value, SignInAgainError)


@pytest.mark.asyncio
async def test_login_unexpected_status_includes_status_and_description() -> None:
    fake = FakeAws()
    fake.poll_responses = [(500, {"error": "server_error", "error_description": "boom"})]
    with pytest.raises(SsoLoginError, match="HTTP 500 server_error: boom"):
        await run_login(fake)


@pytest.mark.asyncio
async def test_login_non_json_poll_error_includes_status_and_excerpt() -> None:
    fake = FakeAws()

    def gateway(request: httpx.Request) -> httpx.Response:
        fake.requests.append(request)
        return httpx.Response(502, text="<html>bad gateway</html>")

    async with httpx.AsyncClient(transport=httpx.MockTransport(gateway)) as client:
        with pytest.raises(SsoLoginError, match="HTTP 502 <html>bad gateway</html>"):
            await aws_sso.run_sso_login_flow(
                START_URL, SSO_REGION, on_url=noop, on_user_code=noop, http_client=client, sleep=FakeSleep()
            )


@pytest.mark.asyncio
async def test_login_times_out_after_expires_in() -> None:
    fake = FakeAws()
    fake.device_body = {**fake.device_body, "expiresIn": 3, "interval": 1}
    fake.poll_responses = [PENDING] * 10
    sleep = FakeSleep()

    with pytest.raises(SsoLoginError, match="Timed out"):
        await run_login(fake, sleep=sleep)
    assert sleep.calls == [1, 1, 1]
    assert len(fake.requests_to("/token")) == 3
    assert fake.requests_to("/assignment/accounts") == []


@pytest.mark.asyncio
async def test_login_uses_default_interval_and_ttl_when_missing() -> None:
    fake = FakeAws()
    fake.device_body = {**fake.device_body, "interval": 0, "expiresIn": 0}
    _, _, sleep = await run_login(fake)
    assert sleep.calls == [5, 5]


@pytest.mark.asyncio
async def test_login_registration_and_device_authorization_failures() -> None:
    fake = FakeAws()
    fake.register_status = 400
    fake.register_body = {"error": "invalid_request", "error_description": "clientName is required"}
    pattern = "client registration failed \\(HTTP 400 invalid_request: clientName is required\\)"
    with pytest.raises(SsoLoginError, match=pattern):
        await run_login(fake)
    assert fake.trail() == [(OIDC_HOST, "/client/register")]

    fake = FakeAws()
    fake.device_status = 401
    fake.device_body = {"error": "invalid_client", "error_description": "bad client"}
    with pytest.raises(SsoLoginError, match="device authorization failed \\(HTTP 401 invalid_client: bad client\\)"):
        await run_login(fake)


@pytest.mark.asyncio
async def test_login_incomplete_responses_fail() -> None:
    fake = FakeAws()
    fake.register_body = {
        "clientId": "fake-client-id",
        "clientSecret": "fake-client-secret",
    }  # no clientSecretExpiresAt
    with pytest.raises(SsoLoginError, match="incomplete"):
        await run_login(fake)

    fake = FakeAws()
    fake.device_body = {"deviceCode": "fake-device-code", "userCode": "ABCD-EFGH", "expiresIn": 600, "interval": 5}
    with pytest.raises(SsoLoginError, match="incomplete"):
        await run_login(fake)

    fake = FakeAws()
    fake.poll_responses = [(200, {"expiresIn": 60})]  # no accessToken
    with pytest.raises(SsoLoginError, match="accessToken"):
        await run_login(fake)
    assert fake.requests_to("/assignment/accounts") == []


@pytest.mark.asyncio
async def test_login_publishes_nothing_for_an_incomplete_device_response() -> None:
    fake = FakeAws()
    fake.device_body = {"deviceCode": "fake-device-code", "userCode": "ABCD-EFGH", "expiresIn": 600, "interval": 5}
    urls: list[str] = []
    codes: list[str] = []
    opened: list[str] = []
    async with httpx.AsyncClient(transport=httpx.MockTransport(fake.handler)) as client:
        with pytest.raises(SsoLoginError, match="incomplete"):
            await aws_sso.run_sso_login_flow(
                START_URL,
                SSO_REGION,
                on_url=urls.append,
                on_user_code=codes.append,
                http_client=client,
                sleep=FakeSleep(),
                open_browser=opened.append,
            )
    assert urls == [] and codes == [] and opened == []
    assert fake.trail() == [(OIDC_HOST, "/client/register"), (OIDC_HOST, "/device_authorization")]


@pytest.mark.asyncio
async def test_login_portal_401_fails() -> None:
    fake = FakeAws()
    fake.accounts_pages = [{"accountList": []}]

    def unauthorized(request: httpx.Request) -> httpx.Response:
        if request.url.path != "/assignment/accounts":
            return fake.handler(request)
        fake.requests.append(request)
        return httpx.Response(401, json={"message": "Session token not found or invalid"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(unauthorized)) as client:
        with pytest.raises(
            SsoLoginError, match="/assignment/accounts request failed \\(HTTP 401.*Session token not found"
        ):
            await aws_sso.run_sso_login_flow(
                START_URL,
                SSO_REGION,
                on_url=noop,
                on_user_code=noop,
                http_client=client,
                sleep=FakeSleep(),
                open_browser=None,
            )
    assert len(fake.requests_to("/assignment/accounts")) == 1


@pytest.mark.asyncio
async def test_login_stops_on_a_repeated_pagination_cursor() -> None:
    fake = FakeAws()
    loop_page = {"accountList": [{"accountId": "111111111111", "accountName": "Prod"}], "nextToken": "page-1"}
    fake.accounts_pages = [loop_page, {**loop_page, "accountList": []}]
    fake.roles_pages = {"111111111111": [{"roleList": [{"accountId": "111111111111", "roleName": "PowerUserAccess"}]}]}

    tokens, _, _ = await run_login(fake)

    assert tokens.account_id == "111111111111"
    assert len(fake.requests_to("/assignment/accounts")) == 2


@pytest.mark.asyncio
async def test_login_rejects_invalid_region_and_empty_start_url_before_any_request() -> None:
    fake = FakeAws()
    with pytest.raises(SsoLoginError, match="not a valid AWS SSO region"):
        await run_login(fake, sso_region="us-east-1.example.com")
    with pytest.raises(SsoLoginError, match="start URL"):
        await run_login(fake, start_url="   ")
    assert fake.requests == []


@pytest.mark.asyncio
async def test_login_normalizes_region_and_start_url() -> None:
    fake = FakeAws()
    tokens, _, _ = await run_login(fake, sso_region=" US-Gov-West-1 ", start_url=f"  {START_URL}  ")
    assert tokens.sso_region == "us-gov-west-1"
    assert tokens.start_url == START_URL
    hosts = {request.url.host for request in fake.requests}
    assert hosts == {"oidc.us-gov-west-1.amazonaws.com", "portal.sso.us-gov-west-1.amazonaws.com"}


@pytest.mark.asyncio
async def test_login_does_not_close_an_injected_client() -> None:
    fake = FakeAws()
    async with httpx.AsyncClient(transport=httpx.MockTransport(fake.handler)) as client:
        await aws_sso.run_sso_login_flow(
            START_URL,
            SSO_REGION,
            on_url=noop,
            on_user_code=noop,
            select_account_role=pick_first,
            http_client=client,
            sleep=FakeSleep(),
            open_browser=None,
        )
        assert not client.is_closed


@pytest.mark.asyncio
async def test_default_browser_is_resolved_at_call_time(
    monkeypatch: pytest.MonkeyPatch, no_real_browser: list[str]
) -> None:
    async def login() -> aws_sso.AwsSsoTokens:
        fake = FakeAws()
        async with httpx.AsyncClient(transport=httpx.MockTransport(fake.handler)) as client:
            return await aws_sso.run_sso_login_flow(
                START_URL,
                SSO_REGION,
                on_url=noop,
                on_user_code=noop,
                select_account_role=pick_first,
                http_client=client,
                sleep=FakeSleep(),
            )

    # With neither a fake nor a patch, the suite-wide guard records the attempt and refuses it;
    # the flow carries on exactly as it does for a machine with no browser.
    assert (await login()).access_token == "fake-access-token"
    assert no_real_browser == [VERIFY_URL_COMPLETE]
    no_real_browser.clear()

    opened: list[str] = []
    monkeypatch.setattr(aws_sso.webbrowser, "open", opened.append)
    assert (await login()).access_token == "fake-access-token"
    assert opened == [VERIFY_URL_COMPLETE]


@pytest.mark.asyncio
async def test_login_owns_and_closes_its_client(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeAws()
    created: list[httpx.AsyncClient] = []
    real_client = httpx.AsyncClient

    def make_client(**kwargs: Any) -> httpx.AsyncClient:
        client = real_client(transport=httpx.MockTransport(fake.handler), **kwargs)
        created.append(client)
        return client

    monkeypatch.setattr(httpx, "AsyncClient", make_client)

    tokens = await aws_sso.run_sso_login_flow(
        START_URL,
        SSO_REGION,
        on_url=noop,
        on_user_code=noop,
        select_account_role=pick_first,
        sleep=FakeSleep(),
        open_browser=None,
    )

    assert tokens.access_token == "fake-access-token"
    assert len(created) == 1
    assert created[0].is_closed


@pytest.mark.asyncio
async def test_login_wraps_transport_failures() -> None:
    def offline(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("dial tcp: unreachable", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(offline)) as client:
        with pytest.raises(SsoLoginError, match="request failed") as excinfo:
            await aws_sso.run_sso_login_flow(
                START_URL, SSO_REGION, on_url=noop, on_user_code=noop, http_client=client, sleep=FakeSleep()
            )
    assert not isinstance(excinfo.value, SignInAgainError)


# --- AwsSsoCredentialManager -----------------------------------------------


def refresh_bodies(fake: FakeAws) -> list[dict[str, Any]]:
    return [json.loads(request.content) for request in fake.requests_to("/token")]


@pytest.mark.asyncio
async def test_access_token_skips_refresh_outside_the_leeway() -> None:
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover - must not be hit
        raise AssertionError("refresh should not be called for a valid token")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        manager = AwsSsoCredentialManager(
            make_tokens(access_expires_at=time.time() + REFRESH_LEEWAY_SECONDS + 600), http_client=client
        )
        assert await manager.access_token() == "fake-access-token"


@pytest.mark.asyncio
async def test_access_token_refreshes_inside_the_leeway_and_persists() -> None:
    fake = FakeAws()
    persisted: list[AwsSsoTokens] = []
    before = time.time()
    async with httpx.AsyncClient(transport=httpx.MockTransport(fake.handler)) as client:
        manager = AwsSsoCredentialManager(
            make_tokens(access_expires_at=time.time() + REFRESH_LEEWAY_SECONDS - 1),
            persist=persisted.append,
            http_client=client,
        )
        assert await manager.access_token() == "fake-refreshed-access-token"
        assert await manager.access_token() == "fake-refreshed-access-token"  # reuses the refreshed token

    assert refresh_bodies(fake) == [
        {
            "clientId": "fake-client-id",
            "clientSecret": "fake-client-secret",
            "grantType": "refresh_token",
            "refreshToken": "fake-refresh-token",
        }
    ]
    assert persisted == [manager.tokens]
    assert manager.tokens.refresh_token == "fake-refreshed-refresh-token"
    assert manager.tokens.access_expires_at == pytest.approx(before + 28800, abs=60)
    assert (manager.tokens.account_id, manager.tokens.role_name) == ("111111111111", "AdministratorAccess")


@pytest.mark.asyncio
async def test_refresh_keeps_previous_refresh_token_when_omitted() -> None:
    fake = FakeAws()
    fake.refresh_responses = [(200, {"accessToken": "rotated-access-token", "expiresIn": 3600, "tokenType": "Bearer"})]
    async with httpx.AsyncClient(transport=httpx.MockTransport(fake.handler)) as client:
        manager = AwsSsoCredentialManager(make_tokens(access_expires_at=0.0), http_client=client)
        assert await manager.access_token() == "rotated-access-token"
    assert manager.tokens.refresh_token == "fake-refresh-token"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "body"),
    [
        (400, {"error": "invalid_grant", "error_description": "refresh token has expired"}),
        (401, {"error": "invalid_client"}),
    ],
)
async def test_refresh_rejections_require_sign_in_again(status: int, body: dict[str, Any]) -> None:
    fake = FakeAws()
    fake.refresh_responses = [(status, body)]
    persisted: list[AwsSsoTokens] = []
    async with httpx.AsyncClient(transport=httpx.MockTransport(fake.handler)) as client:
        manager = AwsSsoCredentialManager(
            make_tokens(access_expires_at=0.0), persist=persisted.append, http_client=client
        )
        with pytest.raises(SignInAgainError, match="sign in again"):
            await manager.access_token()
    assert persisted == []
    assert manager.tokens.access_token == "fake-access-token"


@pytest.mark.asyncio
async def test_expired_client_secret_requires_sign_in_again_without_a_request() -> None:
    fake = FakeAws()
    async with httpx.AsyncClient(transport=httpx.MockTransport(fake.handler)) as client:
        manager = AwsSsoCredentialManager(
            make_tokens(access_expires_at=0.0, client_secret_expires_at=time.time() - 1), http_client=client
        )
        with pytest.raises(SignInAgainError, match="client registration expired"):
            await manager.access_token()
    assert fake.requests == []


@pytest.mark.asyncio
async def test_refresh_server_error_is_not_a_sign_in_again_error() -> None:
    fake = FakeAws()
    fake.refresh_responses = [(500, {"error": "server_error", "error_description": "try later"})]
    async with httpx.AsyncClient(transport=httpx.MockTransport(fake.handler)) as client:
        manager = AwsSsoCredentialManager(make_tokens(access_expires_at=0.0), http_client=client)
        with pytest.raises(
            AwsSsoError, match="AWS token refresh failed \\(HTTP 500 server_error: try later\\)"
        ) as excinfo:
            await manager.access_token()
    assert not isinstance(excinfo.value, SignInAgainError)


@pytest.mark.asyncio
async def test_credentials_exchange_converts_ms_and_caches() -> None:
    fake = FakeAws()
    fake.credentials_responses = [(200, creds_body(expires_in=3600))]
    async with httpx.AsyncClient(transport=httpx.MockTransport(fake.handler)) as client:
        manager = AwsSsoCredentialManager(make_tokens(), http_client=client)
        first = await manager.credentials()
        second = await manager.credentials()

    assert (first.access_key, first.secret_key, first.session_token) == (
        "fake-access-key",
        "fake-secret-key",
        "fake-session-token",
    )
    assert first.expiration == pytest.approx(time.time() + 3600, abs=60)
    assert second is first
    requests = fake.requests_to("/federation/credentials")
    assert len(requests) == 1  # cached: the second call never hit the network
    assert requests[0].method == "GET"
    assert dict(requests[0].url.params) == {"account_id": "111111111111", "role_name": "AdministratorAccess"}
    assert requests[0].headers["x-amz-sso_bearer_token"] == "fake-access-token"
    assert fake.requests_to("/token") == []  # access token still valid: no refresh


@pytest.mark.asyncio
async def test_credentials_reexchange_after_invalidate() -> None:
    fake = FakeAws()
    fake.credentials_responses = [(200, creds_body()), (200, creds_body())]
    async with httpx.AsyncClient(transport=httpx.MockTransport(fake.handler)) as client:
        manager = AwsSsoCredentialManager(make_tokens(), http_client=client)
        await manager.credentials()
        manager.invalidate()
        await manager.credentials()
    assert len(fake.requests_to("/federation/credentials")) == 2


@pytest.mark.asyncio
async def test_credentials_reexchange_when_within_the_leeway() -> None:
    fake = FakeAws()
    fake.credentials_responses = [(200, creds_body(expires_in=100)), (200, creds_body(expires_in=3600))]
    async with httpx.AsyncClient(transport=httpx.MockTransport(fake.handler)) as client:
        manager = AwsSsoCredentialManager(make_tokens(), http_client=client)
        short = await manager.credentials()
        long = await manager.credentials()
        await manager.credentials()  # the long-lived credentials are still cached
    assert short.expiration == pytest.approx(time.time() + 100, abs=60)
    assert long.expiration == pytest.approx(time.time() + 3600, abs=60)
    assert len(fake.requests_to("/federation/credentials")) == 2


@pytest.mark.asyncio
async def test_credentials_401_refreshes_once_then_succeeds() -> None:
    fake = FakeAws()
    fake.credentials_responses = [(401, {"message": "Session token not found or invalid"}), (200, creds_body())]
    persisted: list[AwsSsoTokens] = []
    async with httpx.AsyncClient(transport=httpx.MockTransport(fake.handler)) as client:
        manager = AwsSsoCredentialManager(make_tokens(), persist=persisted.append, http_client=client)
        creds = await manager.credentials()

    assert creds.access_key == "fake-access-key"
    assert [r.headers["x-amz-sso_bearer_token"] for r in fake.requests_to("/federation/credentials")] == [
        "fake-access-token",
        "fake-refreshed-access-token",
    ]
    assert persisted == [manager.tokens]
    assert manager.tokens.access_token == "fake-refreshed-access-token"


@pytest.mark.asyncio
async def test_credentials_401_twice_requires_sign_in_again() -> None:
    fake = FakeAws()
    fake.credentials_responses = [(401, {"message": "nope"}), (401, {"message": "nope"})]
    async with httpx.AsyncClient(transport=httpx.MockTransport(fake.handler)) as client:
        manager = AwsSsoCredentialManager(make_tokens(), http_client=client)
        with pytest.raises(SignInAgainError, match="sign in again"):
            await manager.credentials()
    assert len(fake.requests_to("/federation/credentials")) == 2
    assert len(fake.requests_to("/token")) == 1


@pytest.mark.asyncio
async def test_credentials_401_with_failed_refresh_requires_sign_in_again() -> None:
    fake = FakeAws()
    fake.credentials_responses = [(401, {"message": "nope"})]
    fake.refresh_responses = [(400, {"error": "invalid_grant"})]
    async with httpx.AsyncClient(transport=httpx.MockTransport(fake.handler)) as client:
        manager = AwsSsoCredentialManager(make_tokens(), http_client=client)
        with pytest.raises(SignInAgainError, match="invalid_grant"):
            await manager.credentials()
    assert len(fake.requests_to("/federation/credentials")) == 1


@pytest.mark.asyncio
async def test_credentials_refreshes_an_expired_access_token_first() -> None:
    fake = FakeAws()
    async with httpx.AsyncClient(transport=httpx.MockTransport(fake.handler)) as client:
        manager = AwsSsoCredentialManager(make_tokens(access_expires_at=0.0), http_client=client)
        await manager.credentials()
    assert [r.url.path for r in fake.requests] == ["/token", "/federation/credentials"]
    assert (
        fake.requests_to("/federation/credentials")[0].headers["x-amz-sso_bearer_token"]
        == "fake-refreshed-access-token"
    )


@pytest.mark.asyncio
async def test_credentials_other_http_errors_raise_credentials_error() -> None:
    fake = FakeAws()
    fake.credentials_responses = [(404, {"message": "role not found"})]
    async with httpx.AsyncClient(transport=httpx.MockTransport(fake.handler)) as client:
        manager = AwsSsoCredentialManager(make_tokens(), http_client=client)
        with pytest.raises(AwsCredentialsError, match="HTTP 404.*role not found") as excinfo:
            await manager.credentials()
    assert not isinstance(excinfo.value, SignInAgainError)
    assert len(fake.requests_to("/federation/credentials")) == 1


@pytest.mark.asyncio
async def test_credentials_non_json_error_includes_excerpt() -> None:
    fake = FakeAws()
    fake.credentials_responses = [(403, "<html>Forbidden</html>")]
    async with httpx.AsyncClient(transport=httpx.MockTransport(fake.handler)) as client:
        manager = AwsSsoCredentialManager(make_tokens(), http_client=client)
        with pytest.raises(AwsCredentialsError, match="HTTP 403 <html>Forbidden</html>"):
            await manager.credentials()


@pytest.mark.asyncio
async def test_credentials_transient_errors_retry_once_after_sleep() -> None:
    fake = FakeAws()
    fake.credentials_responses = [
        (429, {"message": "too many requests"}),
        (503, {"message": "unavailable"}),
        (200, creds_body()),
    ]
    sleep = FakeSleep()
    async with httpx.AsyncClient(transport=httpx.MockTransport(fake.handler)) as client:
        manager = AwsSsoCredentialManager(make_tokens(), http_client=client, sleep=sleep)
        with pytest.raises(AwsCredentialsError, match="HTTP 503"):
            await manager.credentials()
    assert sleep.calls == [aws_sso.TRANSIENT_RETRY_DELAY_SECONDS]
    assert len(fake.requests_to("/federation/credentials")) == 2

    fake = FakeAws()
    fake.credentials_responses = [(503, {"message": "unavailable"}), (200, creds_body())]
    sleep = FakeSleep()
    async with httpx.AsyncClient(transport=httpx.MockTransport(fake.handler)) as client:
        manager = AwsSsoCredentialManager(make_tokens(), http_client=client, sleep=sleep)
        assert (await manager.credentials()).access_key == "fake-access-key"
    assert sleep.calls == [aws_sso.TRANSIENT_RETRY_DELAY_SECONDS]
    assert len(fake.requests_to("/federation/credentials")) == 2


@pytest.mark.asyncio
async def test_credentials_malformed_payload_fails() -> None:
    fake = FakeAws()
    fake.credentials_responses = [(200, {})]
    async with httpx.AsyncClient(transport=httpx.MockTransport(fake.handler)) as client:
        manager = AwsSsoCredentialManager(make_tokens(), http_client=client)
        with pytest.raises(AwsCredentialsError, match="roleCredentials"):
            await manager.credentials()

    fake = FakeAws()
    fake.credentials_responses = [
        (200, {"roleCredentials": {"accessKeyId": "k", "secretAccessKey": "s", "expiration": 1_900_000_000_000}})
    ]
    async with httpx.AsyncClient(transport=httpx.MockTransport(fake.handler)) as client:
        manager = AwsSsoCredentialManager(make_tokens(), http_client=client)
        creds = await manager.credentials()
    assert creds == AwsCredentials(access_key="k", secret_key="s", session_token=None, expiration=1_900_000_000.0)


@pytest.mark.asyncio
async def test_credentials_transport_failure_raises_credentials_error() -> None:
    def offline(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("dial tcp: unreachable", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(offline)) as client:
        manager = AwsSsoCredentialManager(make_tokens(), http_client=client)
        with pytest.raises(AwsCredentialsError, match="request failed"):
            await manager.credentials()


@pytest.mark.asyncio
async def test_concurrent_credentials_calls_exchange_once() -> None:
    fake = FakeAws()

    async def slow_handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0)
        return fake.handler(request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(slow_handler)) as client:
        manager = AwsSsoCredentialManager(make_tokens(), http_client=client)
        results = await asyncio.gather(*(manager.credentials() for _ in range(5)))
    assert all(cred is results[0] for cred in results)
    assert len(fake.requests_to("/federation/credentials")) == 1


@pytest.mark.asyncio
async def test_detect_portal_region_reads_link_and_csp_headers() -> None:
    def link_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            302,
            headers={"Link": "<https://portal.sso.eu-west-2.amazonaws.com/>; rel=preconnect; crossorigin"},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(link_handler)) as client:
        assert await aws_sso.detect_portal_region(START_URL, http_client=client) == "eu-west-2"

    def csp_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={
                "Content-Security-Policy": (
                    "frame-ancestors 'none'; report-uri https://log.sso-portal.ap-southeast-1.amazonaws.com/log"
                )
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(csp_handler)) as client:
        assert await aws_sso.detect_portal_region(START_URL, http_client=client) == "ap-southeast-1"


@pytest.mark.asyncio
async def test_detect_portal_region_skips_non_awsapps_hosts_and_swallows_network_errors() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        raise httpx.ConnectError("offline", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        assert await aws_sso.detect_portal_region("https://internal.example.com/start", http_client=client) is None
        assert seen == []
        assert await aws_sso.detect_portal_region("http://example.awsapps.com/start", http_client=client) is None
        assert seen == []
        assert await aws_sso.detect_portal_region(START_URL, http_client=client) is None
        assert len(seen) == 1


@pytest.mark.asyncio
async def test_login_device_authorization_invalid_request_reports_portal_region_mismatch() -> None:
    fake = FakeAws()
    fake.device_status = 400
    fake.device_body = {"error": "invalid_request", "error_description": "Invalid request"}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "HEAD" and request.url.host == "example.awsapps.com":
            fake.requests.append(request)
            return httpx.Response(
                302,
                headers={"Link": "<https://portal.sso.eu-west-2.amazonaws.com/>; rel=preconnect; crossorigin"},
            )
        return fake.handler(request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(SsoLoginError, match="in 'eu-west-2', not 'us-east-1'") as excinfo:
            await aws_sso.run_sso_login_flow(
                START_URL,
                SSO_REGION,
                on_url=noop,
                on_user_code=noop,
                http_client=client,
                sleep=FakeSleep(),
                open_browser=None,
            )
    assert "HTTP 400 invalid_request: Invalid request" in str(excinfo.value)


@pytest.mark.asyncio
async def test_missing_refresh_token_requires_sign_in_again_without_a_request() -> None:
    fake = FakeAws()
    async with httpx.AsyncClient(transport=httpx.MockTransport(fake.handler)) as client:
        manager = AwsSsoCredentialManager(make_tokens(access_expires_at=0.0, refresh_token=""), http_client=client)
        with pytest.raises(SignInAgainError, match="no refresh token"):
            await manager.access_token()
    assert fake.requests == []
