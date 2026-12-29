"""Shared pytest configuration for the repository."""

import gc
import os
import tempfile
import webbrowser
from collections.abc import Iterator
from pathlib import Path

import pytest
from dotenv import load_dotenv

from kolega_code.cli.config import API_KEY_ENV

from . import _tmp_path_cache


# A TUI test mounts and drops a whole Textual app, so the default thresholds trip
# a generation-2 pass about once per test, and each pass scans the live heap
# (~300 ms on the settings tests). Collecting once per interval instead of once
# per test drops that to a handful of passes; the peak heap tracks the interval.
GC_THRESHOLDS = (20_000, 50, 2_000)
GC_COLLECT_TEST_INTERVAL = 50
_tests_since_collection = 0


CLI_CONFIG_ENV_KEYS = {
    "KOLEGA_CODE_PROVIDER",
    "KOLEGA_CODE_MODEL",
    "KOLEGA_CODE_FAST_PROVIDER",
    "KOLEGA_CODE_FAST_MODEL",
    "KOLEGA_CODE_EDIT_PROVIDER",
    "KOLEGA_CODE_EDIT_MODEL",
    "KOLEGA_CODE_THINKING_PROVIDER",
    "KOLEGA_CODE_THINKING_MODEL",
    "KOLEGA_CODE_THINKING_EFFORT",
    "KOLEGA_CODE_THINKING_TOKENS",
    "KOLEGA_CODE_ENVIRONMENT",
    "KOLEGA_CODE_LSP",
    "KOLEGA_CODE_SHARE_ALLOWED_ORIGINS",
    "KOLEGA_CODE_CUSTOM_ENDPOINTS",
    "KOLEGA_CODE_ENDPOINT_URL",
    "KOLEGA_CODE_ENDPOINT_STYLE",
    "KOLEGA_CODE_ENDPOINT_API_KEY",
    "KOLEGA_CODE_ENDPOINT_CONTEXT",
    "KOLEGA_CODE_ENDPOINT_MAX_OUTPUT",
    "KOLEGA_CODE_ENDPOINT_VISION",
    "KOLEGA_CODE_ENDPOINT_THINKING",
    "KOLEGA_CODE_ENDPOINT_REASONING",
    "KOLEGA_CODE_ENDPOINT_TEMPERATURE",
    "CLOUDFLARE_ACCOUNT_ID",
    "CLOUDFLARE_AI_GATEWAY_ID",
    "AI_GATEWAY_API_KEY",
    "KOLEGA_CODE_VERCEL_AI_GATEWAY_PROVIDER_ORDER",
    "KOLEGA_CODE_VERCEL_AI_GATEWAY_SORT",
    "KOLEGA_CODE_VERCEL_AI_GATEWAY_CATALOG",
    "KOLEGA_CODE_DISABLE_VERCEL_AI_GATEWAY_CATALOG",
    "BEDROCK_API_KEY",
    "AWS_REGION",
    "AWS_DEFAULT_REGION",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AWS_PROFILE",
    "AWS_SHARED_CREDENTIALS_FILE",
    "AWS_SSO_START_URL",
    "AWS_SSO_REGION",
    "KOLEGA_CODE_BEDROCK_CATALOG",
    "KOLEGA_CODE_DISABLE_BEDROCK_CATALOG",
}


def pytest_configure() -> None:
    """Load local test environment variables before test modules import."""
    load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)
    if os.environ.get("KOLEGA_TEST_TMP_PATH_CACHE", "1") != "0":
        _tmp_path_cache.install()


def pytest_sessionstart(session: pytest.Session) -> None:
    """Collect once up front, then let the widened thresholds stand."""
    gc.collect()
    gc.set_threshold(*GC_THRESHOLDS)


def pytest_runtest_teardown(item: pytest.Item, nextitem: pytest.Item | None) -> None:
    """Bound the postponed garbage: one full collection per interval."""
    global _tests_since_collection
    _tests_since_collection += 1
    if _tests_since_collection >= GC_COLLECT_TEST_INTERVAL:
        _tests_since_collection = 0
        gc.collect()


@pytest.fixture
def isolated_cli_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Remove process CLI config so unit tests don't depend on a developer .env."""
    for key in {*API_KEY_ENV.values(), *CLI_CONFIG_ENV_KEYS}:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("KOLEGA_CODE_STATE_DIR", str(tmp_path / "state"))
    # No unit test may reach a developer's real AWS credentials through the shared file.
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "no-aws-credentials"))


@pytest.fixture
def hermetic_git_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run git subprocesses without the developer's global/system config.

    CI runners have neither, so a test that silently depends on a personal
    ``~/.gitconfig`` (``init.defaultBranch``, ``merge.ff``, ``commit.gpgsign``,
    ``core.hooksPath``, ``pull.rebase``) passes locally and fails in CI. Opt in
    from any module that shells out to git.

    ``os.devnull`` is git's documented way to skip a configuration level, so no
    file is created and a test's ``tmp_path`` stays exactly as the test left it.
    """
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_TERMINAL_PROMPT", "0")


@pytest.fixture(autouse=True)
def isolated_temp_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Point the process temp dir at the test's tmp_path for full isolation.

    tempfile caches its probe in ``tempfile.tempdir``; pre-seeding the cache
    redirects gettempdir/mkstemp/mkdtemp without env vars. Session scratchpads
    (kolega_code.scratchpad) resolve under it, so agent and TUI tests never
    touch the developer's real temp dir.
    """
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))


@pytest.fixture(autouse=True)
def no_real_browser(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """Keep ``webbrowser`` from reaching the developer's desktop.

    OAuth and device-code sign-in flows open the system browser by default. A
    test that drives one without passing ``open_browser=False`` or a fake must
    fail here instead of popping a window on the machine running the suite.
    Returns the URLs that were attempted; the test fails at teardown if any
    were, because sign-in flows swallow browser errors by design.
    """
    opened: list[str] = []

    def refuse(url: str, *args: object, **kwargs: object) -> bool:
        opened.append(str(url))
        raise AssertionError(
            f"a test tried to open a real browser at {url!r}; pass open_browser=False or patch webbrowser.open"
        )

    for name in ("open", "open_new", "open_new_tab"):
        monkeypatch.setattr(webbrowser, name, refuse)
    yield opened
    assert not opened, (
        f"a test tried to open a real browser at {opened!r}; pass open_browser=False or patch webbrowser.open"
    )
