"""Amazon Bedrock on the Settings → Providers page, in onboarding, and through /login bedrock."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest

from kolega_code.auth.aws_sso import AwsSsoTokens, SsoAccountRole
from kolega_code.cli import messages
from kolega_code.cli.session_store import SessionStore
from kolega_code.cli.settings import SettingsStore
from kolega_code.llm import bedrock
from kolega_code.llm.specs import bedrock_catalog

from ._app_test_utils import install_fake_agents, stage_provider_api_key, wait_for_layout, wait_for_onboarding_screen
from .test_tui_settings_screens import _configured_app, _open_settings

PROVIDER = "bedrock"
REGION = "us-east-1"
BASE_URL = f"https://bedrock-runtime.{REGION}.amazonaws.com"
MODEL = bedrock_catalog.DEFAULT_MODEL


def _tokens(**overrides: Any) -> AwsSsoTokens:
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


async def _highlight(screen: Any, pilot: Any, provider: str) -> None:
    from textual.widgets import OptionList

    provider_list = screen.query_one("#provider_list", OptionList)
    provider_list.highlighted = provider_list.get_option_index(f"provider_row_{provider}")
    await wait_for_layout(pilot, lambda: screen.credential_provider == provider)


def _row(screen: Any, provider: str) -> str:
    from textual.widgets import OptionList

    provider_list = screen.query_one("#provider_list", OptionList)
    return str(provider_list.get_option_at_index(provider_list.get_option_index(f"provider_row_{provider}")).prompt)


@pytest.mark.asyncio
async def test_region_and_sign_in_controls_are_shown_only_for_bedrock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, isolated_cli_env: None
) -> None:
    pytest.importorskip("textual")
    from textual.widgets import Button, Input

    app, _ = _configured_app(tmp_path, monkeypatch)

    async with app.run_test(size=(100, 40)) as pilot:
        screen = await _open_settings(pilot, app, "providers")
        assert screen.query_one("#provider_account_id_input").display is False
        assert screen.query_one("#provider_bedrock_sso").display is False

        await _highlight(screen, pilot, PROVIDER)

        assert screen.query_one("#provider_account_id_input").display is True
        assert str(screen.query_one("#provider_account_id_label").render()) == "AWS region"
        assert screen.query_one("#provider_account_id_input", Input).placeholder == messages.BEDROCK_REGION_PLACEHOLDER
        assert screen.query_one("#provider_account_id_hint").display is True
        assert screen.query_one("#provider_bedrock_sso").display is True
        assert screen.query_one("#provider_bedrock_login", Button).label == "Sign in with AWS"
        assert screen.query_one("#provider_bedrock_logout", Button).disabled is True
        assert screen.query_one("#provider_api_key_input", Input).placeholder == messages.BEDROCK_API_KEY_PLACEHOLDER

        await _highlight(screen, pilot, "deepseek")
        assert screen.query_one("#provider_account_id_input").display is False
        assert screen.query_one("#provider_bedrock_sso").display is False


@pytest.mark.asyncio
async def test_typed_region_stages_reports_and_applies_normalized(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, isolated_cli_env: None
) -> None:
    pytest.importorskip("textual")
    from textual.widgets import Input

    app, settings_store = _configured_app(tmp_path, monkeypatch)

    async with app.run_test(size=(100, 40)) as pilot:
        screen = await _open_settings(pilot, app, "providers")
        await stage_provider_api_key(screen, pilot, PROVIDER, "abk-test-token")
        assert "region missing" in _row(screen, PROVIDER)

        screen.query_one("#provider_account_id_input", Input).value = " US-East-1 "
        await wait_for_layout(pilot, lambda: "region missing" not in _row(screen, PROVIDER))
        assert screen.dirty is True

        await app._save_settings_from_ui()

        saved = settings_store.load()
        assert saved.bedrock_region == REGION
        assert saved.get_api_key(PROVIDER) == "abk-test-token"
        assert screen.query_one("#provider_account_id_input", Input).value == REGION
        await wait_for_layout(pilot, lambda: screen.dirty is False)


@pytest.mark.asyncio
async def test_invalid_region_blocks_apply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, isolated_cli_env: None
) -> None:
    pytest.importorskip("textual")
    from textual.widgets import Input

    app, settings_store = _configured_app(tmp_path, monkeypatch)

    async with app.run_test(size=(100, 40)) as pilot:
        screen = await _open_settings(pilot, app, "providers")
        await _highlight(screen, pilot, PROVIDER)
        screen.query_one("#provider_account_id_input", Input).value = "mars-north-1"
        await wait_for_layout(pilot, lambda: screen.dirty is True)

        await app._save_settings_from_ui()

        assert "AWS region" in str(screen.query_one("#settings_status").render())
        assert settings_store.load().bedrock_region is None
        assert screen.dirty is True


@pytest.mark.asyncio
async def test_test_connection_targets_the_typed_region(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, isolated_cli_env: None
) -> None:
    pytest.importorskip("textual")
    from textual.widgets import Input, Static

    from kolega_code.config import ModelProvider

    app, _ = _configured_app(tmp_path, monkeypatch)
    probes: list[dict[str, Any]] = []

    async def fake_probe(provider, model, **kwargs):
        from kolega_code.cli.model_connection import ModelConnectionResult

        probes.append({"provider": provider, "model": model, **kwargs})
        return ModelConnectionResult(True, f"Connected to {provider.value}/{model}.")

    monkeypatch.setattr("kolega_code.cli.tui.settings_panel.test_model_connection", fake_probe)

    async with app.run_test(size=(100, 40)) as pilot:
        screen = await _open_settings(pilot, app, "providers")
        await stage_provider_api_key(screen, pilot, PROVIDER, "abk-test-token")

        await app._test_settings_connection()
        assert probes == []
        assert "AWS region" in str(screen.query_one("#provider_credential_status", Static).render())

        screen.query_one("#provider_account_id_input", Input).value = REGION
        await pilot.pause()
        await app._test_settings_connection()

        assert probes[-1]["provider"] == ModelProvider.BEDROCK
        assert probes[-1]["model"] == MODEL
        assert probes[-1]["api_key"] == "abk-test-token"
        assert probes[-1]["region"] == REGION
        assert probes[-1]["base_url"] == BASE_URL


@pytest.mark.asyncio
async def test_settings_sign_in_with_aws_stages_tokens_until_apply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, isolated_cli_env: None
) -> None:
    pytest.importorskip("textual")
    from textual.widgets import Button, Input

    app, settings_store = _configured_app(tmp_path, monkeypatch)
    calls: list[tuple[str, str]] = []

    async def fake_flow(start_url: str, sso_region: str, *, on_url, on_user_code, **_kwargs):
        calls.append((start_url, sso_region))
        on_user_code("ABCD-EFGH")
        on_url("https://device.sso.us-east-1.amazonaws.com/?user_code=ABCD-EFGH")
        rendered = str(screen.query_one("#provider_credential_status").render())
        assert "https://device.sso.us-east-1.amazonaws.com/?user_code=ABCD-EFGH" in rendered
        assert "shows this code: ABCD-EFGH" in rendered
        return _tokens()

    monkeypatch.setattr("kolega_code.cli.tui.settings_panel.run_sso_login_flow", fake_flow)

    async with app.run_test(size=(100, 40)) as pilot:
        screen = await _open_settings(pilot, app, "providers")
        await _highlight(screen, pilot, PROVIDER)
        assert screen.query_one("#provider_bedrock_login", Button).disabled is False

        await app._settings_login_bedrock()
        assert calls == []
        assert "start URL" in str(screen.query_one("#provider_credential_status").render())

        screen.query_one("#provider_bedrock_start_url", Input).value = "https://d-fake.awsapps.com/start"
        screen.query_one("#provider_bedrock_sso_region", Input).value = "US-EAST-1"
        await pilot.pause()
        await app._settings_login_bedrock()

        assert calls == [("https://d-fake.awsapps.com/start", "us-east-1")]
        staged = screen.pending_oauth_tokens[PROVIDER]
        assert staged["role_name"] == "Engineer"
        assert "Fake Sandbox/Engineer" in str(screen.query_one("#provider_credential_status").render())
        assert screen.query_one("#provider_bedrock_login", Button).label == "Sign in again"
        assert settings_store.load().get_oauth_token(PROVIDER) is None

        await app._save_settings_from_ui()

        saved = settings_store.load()
        stored = saved.get_oauth_token(PROVIDER)
        assert stored is not None and stored["account_id"] == "123456789012"
        assert saved.bedrock_sso_start_url == "https://d-fake.awsapps.com/start"
        assert saved.bedrock_sso_region == "us-east-1"

        app._settings_logout_bedrock()
        assert PROVIDER not in screen.pending_oauth_tokens
        assert screen.query_one("#provider_bedrock_login", Button).label == "Sign in with AWS"


@pytest.mark.asyncio
async def test_login_bedrock_saves_sign_in_and_switches_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, isolated_cli_env: None
) -> None:
    pytest.importorskip("textual")

    # The region comes from the environment so the app can build its config before sign-in.
    monkeypatch.setenv(bedrock.REGION_ENVS[0], REGION)
    app, settings_store = _configured_app(
        tmp_path, monkeypatch, provider=PROVIDER, model=MODEL, env={"AWS_REGION": REGION}
    )
    switches: list[tuple[str, str]] = []
    questions: list[list[str]] = []

    async def fake_flow(
        start_url: str,
        sso_region: str,
        *,
        on_url: Any,
        on_user_code: Any,
        select_account_role: Any = None,
        **_kwargs: Any,
    ) -> AwsSsoTokens:
        on_user_code("ABCD-EFGH")
        on_url("https://device.sso.us-east-1.amazonaws.com/?user_code=ABCD-EFGH")
        assert select_account_role is not None
        chosen = await select_account_role([SsoAccountRole("1", "One", "A"), SsoAccountRole("2", "Two", "B")])
        return _tokens(role_name=chosen.role_name)

    async def fake_choice(question: str, options: list[str], descriptions: Any = None) -> str:
        questions.append(list(options))
        return options[1]

    async def fake_switch(provider: str, model: str) -> None:
        switches.append((provider, model))

    monkeypatch.setattr("kolega_code.cli.tui.command_handlers.run_sso_login_flow", fake_flow)
    monkeypatch.setattr(app, "_ask_user_choice", fake_choice)
    monkeypatch.setattr(app, "_switch_model", fake_switch)

    async with app.run_test(size=(100, 40)):
        await app._command_login("bedrock https://d-fake.awsapps.com/start US-EAST-1")
        await _wait_until(lambda: settings_store.load().get_oauth_token(PROVIDER) is not None)

    stored = settings_store.load().get_oauth_token(PROVIDER)
    assert stored is not None and stored["role_name"] == "B"
    assert settings_store.load().bedrock_sso_start_url == "https://d-fake.awsapps.com/start"
    assert settings_store.load().bedrock_sso_region == "us-east-1"
    assert questions == [["One (1) — A", "Two (2) — B"]]
    assert switches == [(PROVIDER, MODEL)]
    rendered = "\n".join(str(entry.content) for entry in app.conversation_entries)
    assert "ABCD-EFGH" in rendered and "Fake Sandbox/B" in rendered


@pytest.mark.asyncio
async def test_login_bedrock_without_start_url_explains_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, isolated_cli_env: None
) -> None:
    pytest.importorskip("textual")

    app, _ = _configured_app(tmp_path, monkeypatch)
    notices: list[str] = []
    monkeypatch.setattr(app, "_notify_user", lambda message, **_kwargs: notices.append(message))

    async with app.run_test(size=(100, 40)):
        await app._command_login("bedrock")

    assert notices and "/login bedrock <start-url> <sso-region>" in notices[0]


@pytest.mark.asyncio
async def test_onboarding_requires_credential_and_region_and_saves_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, isolated_cli_env: None
) -> None:
    pytest.importorskip("textual")
    from textual.widgets import Input, Select

    from kolega_code.cli.app import KolegaCodeApp

    install_fake_agents(monkeypatch)
    project = tmp_path / "project"
    project.mkdir()
    state_dir = tmp_path / "state"
    store = SessionStore(state_dir)
    settings_store = SettingsStore(state_dir)
    app = KolegaCodeApp(
        project_path=project,
        mode="code",
        store=store,
        settings_store=settings_store,
        session=store.create(project, "code", {}),
        startup_config_error="No provider/model configured.",
    )

    async with app.run_test(size=(100, 40)) as pilot:
        screen = await wait_for_onboarding_screen(app, pilot)
        await screen._continue()
        assert screen.step_index == 1

        screen.query_one("#onboarding_provider", Select).value = PROVIDER
        await wait_for_layout(pilot, lambda: screen.query_one("#onboarding_account_id_panel").display is True)
        assert str(screen.query_one("#onboarding_account_id_label").render()) == "AWS region"
        assert screen.query_one("#onboarding_bedrock_sso_panel").display is True

        await screen._continue()
        assert screen.step_index == 1
        assert "Sign in with AWS" in str(screen.query_one("#onboarding_status").render())

        screen.query_one("#onboarding_api_key", Input).value = "abk-test-token"
        await pilot.pause()
        await screen._continue()
        assert screen.step_index == 1
        assert "AWS_REGION" in str(screen.query_one("#onboarding_status").render())

        screen.query_one("#onboarding_account_id", Input).value = "mars-north-1"
        await screen._continue()
        assert screen.step_index == 1
        assert "AWS region" in str(screen.query_one("#onboarding_status").render())

        screen.query_one("#onboarding_account_id", Input).value = "US-East-1"
        await screen._continue()
        assert screen.step_index == 2
        await screen._continue()
        await screen._finish()
        await pilot.pause()

        saved = settings_store.load()
        assert saved.active_provider == PROVIDER
        assert saved.active_model == MODEL
        assert saved.bedrock_region == REGION
        assert saved.get_api_key(PROVIDER) == "abk-test-token"
        assert app.config is not None and app.config.bedrock_region == REGION


@pytest.mark.asyncio
async def test_settings_invalid_bedrock_sso_region_reports_validation_error_without_raising(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, isolated_cli_env: None
) -> None:
    pytest.importorskip("textual")
    from textual.widgets import Input

    assert bedrock.normalize_sso_region("not-a-region") is None
    app, _ = _configured_app(tmp_path, monkeypatch)

    async with app.run_test(size=(100, 40)) as pilot:
        screen = await _open_settings(pilot, app, "providers")
        await _highlight(screen, pilot, PROVIDER)
        screen.query_one("#provider_bedrock_start_url", Input).value = "https://d-fake.awsapps.com/start"
        screen.query_one("#provider_bedrock_sso_region", Input).value = "not-a-region"
        await pilot.pause()
        error = app._bedrock_sso_error()
        assert error is not None and "Identity Center region" in error


@pytest.mark.asyncio
async def test_onboarding_bedrock_login_displays_url_and_code_together(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, isolated_cli_env: None
) -> None:
    pytest.importorskip("textual")
    from textual.widgets import Select

    from kolega_code.cli.app import KolegaCodeApp

    install_fake_agents(monkeypatch)
    project = tmp_path / "project"
    project.mkdir()
    state_dir = tmp_path / "state"
    store = SessionStore(state_dir)
    settings_store = SettingsStore(state_dir)
    settings = settings_store.load()
    settings.bedrock_sso_start_url = "https://d-fake.awsapps.com/start"
    settings.bedrock_sso_region = "eu-west-2"
    settings_store.save(settings)

    app = KolegaCodeApp(
        project_path=project,
        mode="code",
        store=store,
        settings_store=settings_store,
        session=store.create(project, "code", {}),
        startup_config_error="No provider/model configured.",
    )
    seen_status: list[str] = []

    async with app.run_test(size=(100, 40)) as pilot:
        screen = await wait_for_onboarding_screen(app, pilot)
        await screen._continue()
        screen.query_one("#onboarding_provider", Select).value = PROVIDER
        await wait_for_layout(pilot, lambda: screen.query_one("#onboarding_bedrock_sso_panel").display is True)

        async def fake_flow(start_url: str, sso_region: str, *, on_url: Any, on_user_code: Any, **_kwargs: Any):
            assert (start_url, sso_region) == ("https://d-fake.awsapps.com/start", "eu-west-2")
            on_url("https://device.sso.eu-west-2.amazonaws.com/")
            on_user_code("WXYZ-1234")
            seen_status.append(str(screen.query_one("#onboarding_bedrock_status").render()))
            return _tokens()

        monkeypatch.setattr("kolega_code.cli.tui.onboarding_screen.run_sso_login_flow", fake_flow)
        await screen._login_bedrock()

    assert len(seen_status) == 1
    assert "https://device.sso.eu-west-2.amazonaws.com/" in seen_status[0]
    assert "shows this code: WXYZ-1234" in seen_status[0]


@pytest.mark.asyncio
async def test_settings_sign_in_with_aws_picks_from_multiple_account_roles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, isolated_cli_env: None
) -> None:
    pytest.importorskip("textual")
    from textual.widgets import Button, Input, OptionList

    from kolega_code.cli.tui.settings_screen import SelectAwsRoleScreen

    app, _ = _configured_app(tmp_path, monkeypatch)

    async def fake_flow(
        start_url: str,
        sso_region: str,
        *,
        on_url: Any,
        on_user_code: Any,
        select_account_role: Any = None,
        **_kwargs: Any,
    ) -> AwsSsoTokens:
        assert (start_url, sso_region) == ("https://d-fake.awsapps.com/start", "eu-west-2")
        assert select_account_role is not None
        on_url("https://device.sso.eu-west-2.amazonaws.com/")
        on_user_code("ABCD-EFGH")
        chosen = await select_account_role(
            [
                SsoAccountRole("111111111111", "Dev", "ReadOnly"),
                SsoAccountRole("222222222222", "Prod", "AdminAccess"),
            ]
        )
        return _tokens(account_id=chosen.account_id, account_name=chosen.account_name, role_name=chosen.role_name)

    monkeypatch.setattr("kolega_code.cli.tui.settings_panel.run_sso_login_flow", fake_flow)

    async with app.run_test(size=(100, 80)) as pilot:
        screen = await _open_settings(pilot, app, "providers")
        await _highlight(screen, pilot, PROVIDER)
        screen.query_one("#provider_bedrock_start_url", Input).value = "https://d-fake.awsapps.com/start"
        screen.query_one("#provider_bedrock_sso_region", Input).value = "eu-west-2"
        await pilot.pause()

        # Click the real button: the login must run off the message pump or this modal can never
        # receive the key press that dismisses it.
        login_button = screen.query_one("#provider_bedrock_login", Button)
        login_button.scroll_visible(animate=False)
        await wait_for_layout(
            pilot,
            lambda: login_button.region.width > 0 and 0 <= login_button.region.y < screen.region.height,
        )
        assert await pilot.click("#provider_bedrock_login")
        await wait_for_layout(pilot, lambda: isinstance(app.screen, SelectAwsRoleScreen))
        app.screen.query_one("#aws_role_list", OptionList).highlighted = 1
        await pilot.press("enter")
        await wait_for_layout(pilot, lambda: PROVIDER in screen.pending_oauth_tokens)

        staged = screen.pending_oauth_tokens[PROVIDER]
        assert (staged["account_id"], staged["account_name"], staged["role_name"]) == (
            "222222222222",
            "Prod",
            "AdminAccess",
        )
        assert "Prod/AdminAccess" in str(screen.query_one("#provider_credential_status").render())

        # Cancelling the modal re-enables the button and reports the cancellation cleanly.
        await wait_for_layout(
            pilot,
            lambda: login_button.disabled is False and not login_button.has_class("-active"),
        )
        assert await pilot.click("#provider_bedrock_login")
        await wait_for_layout(pilot, lambda: isinstance(app.screen, SelectAwsRoleScreen))
        await pilot.press("escape")
        await wait_for_layout(
            pilot,
            lambda: (
                "No AWS account or role was chosen." in str(screen.query_one("#provider_credential_status").render())
            ),
        )
        await wait_for_layout(pilot, lambda: login_button.disabled is False)


async def _wait_until(predicate: Any, *, timeout: float = 10.0) -> None:
    import asyncio

    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("Timed out waiting for the background login worker")
        await asyncio.sleep(0.05)
