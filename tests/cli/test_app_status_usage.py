"""The Status tab's Usage card: lifetime baseline + live ledger, rendered
at render time with no pushed state."""

from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from kolega_code.llm.accounting import UsageObservation, reported_cost
from kolega_code.llm.ledger import LlmCallOrigin, UsageLedger, llm_call_origin
from kolega_code.llm.usage import normalize_usage

from ._app_test_utils import build_test_config, install_fake_agents, wait_for_layout


def _build_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("textual")
    from kolega_code.cli.app import KolegaCodeApp
    from kolega_code.cli.config import config_summary
    from kolega_code.cli.session_store import SessionStore

    install_fake_agents(monkeypatch)
    project = tmp_path / "project"
    project.mkdir()
    config = build_test_config(project)
    store = SessionStore(tmp_path / "state")
    session = store.create(project, "code", config_summary(config))
    return KolegaCodeApp(project_path=project, config=config, mode="code", store=store, session=session)


def _settle(ledger, *, inp=0, out=0, cache_read=None, failed=False):
    metadata = {"input_tokens": inp, "output_tokens": out}
    if cache_read is not None:
        metadata["cache_read_input_tokens"] = cache_read
        metadata["cache_write_input_tokens"] = 0
    with llm_call_origin(LlmCallOrigin(kind="sub_agent", agent_name="Investigator")):
        request_id = ledger.begin("anthropic", "m")
    if failed:
        ledger.record_failure(request_id, "boom")
    else:
        ledger.record_response(request_id, normalize_usage(metadata, "anthropic", "m"))


@pytest.mark.asyncio
async def test_fresh_session_renders_compact_empty_usage(tmp_path, monkeypatch):
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        await pilot.pause()
        card = app._usage_summary_lines()
        dashboard = app._format_status_dashboard()

    assert card == "Usage · None yet"
    # Usage lives in its own card, not folded into the Status section.
    assert "Session:" not in dashboard


@pytest.mark.asyncio
async def test_live_settlements_render_compact_totals_and_failed_segment(tmp_path, monkeypatch):
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        await pilot.pause()
        _settle(app._usage_ledger, inp=1_000, out=200, cache_read=800)
        _settle(app._usage_ledger, inp=2_000_000, out=100_000)
        _settle(app._usage_ledger, failed=True)
        card = app._usage_summary_lines()

    assert "Session: [bold]2.1M[/bold] tokens" in card
    assert "In 2M · Out 100.2k" in card
    assert "Cache reads 800" in card
    assert "Requests: 3" in card
    assert "1 failed" in card


@pytest.mark.asyncio
async def test_baseline_and_live_usage_combine(tmp_path, monkeypatch):
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.session.usage = {
            "requests": 10,
            "failed": 0,
            "input_tokens": 5_000,
            "output_tokens": 1_000,
            "total_tokens": 6_000,
            "cache_read_input_tokens": 0,
            "coverage": {"accounted_runs": 1, "pre_accounting_turns": 0, "full": True},
        }
        _settle(app._usage_ledger, inp=3_000, out=1_000)
        card = app._usage_summary_lines()

    assert "Session: [bold]10k[/bold] tokens" in card
    assert "In 8k · Out 2k" in card
    assert "Requests: 11" in card
    assert "(partial)" not in card


@pytest.mark.asyncio
async def test_cache_hit_percentage_renders(tmp_path, monkeypatch):
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        await pilot.pause()
        _settle(app._usage_ledger, inp=200, out=200, cache_read=800)
        _settle(app._usage_ledger, inp=200, out=200, cache_read=800)
        card = app._usage_summary_lines()

    # Normalized input_tokens is inclusive of cache reads: 1000 per request,
    # 800 served from cache → 1600 of 2000 tokens → 80.00%, two decimals.
    assert "Cache reads 1.6k · Cache hit 80.00%" in card


@pytest.mark.asyncio
async def test_cache_hit_percentage_from_baseline(tmp_path, monkeypatch):
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.session.usage = {
            "input_tokens": 10_000,
            "output_tokens": 1_000,
            "total_tokens": 11_000,
            "cache_read_input_tokens": 5_000,
            "coverage": {"accounted_runs": 1, "pre_accounting_turns": 0, "full": True},
        }
        card = app._usage_summary_lines()

    assert "Cache hit 50.00%" in card


@pytest.mark.asyncio
async def test_partial_marker_only_when_turns_predate_accounting(tmp_path, monkeypatch):
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        await pilot.pause()
        app.session.usage = {
            "total_tokens": 100,
            "coverage": {"accounted_runs": 0, "pre_accounting_turns": 3, "full": False},
        }
        with_marker = app._usage_summary_lines()
        app.session.usage["coverage"]["pre_accounting_turns"] = 0
        without_marker = app._usage_summary_lines()

    assert "(partial)" in with_marker
    assert "(partial)" not in without_marker


@pytest.mark.asyncio
async def test_usage_card_widget_renders_and_refreshes(tmp_path, monkeypatch):
    from textual.containers import Vertical
    from textual.widgets import Static

    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        await pilot.pause()
        section = app.query_one("#status_usage_section", Vertical)
        assert section.border_title == "Usage"

        _settle(app._usage_ledger, inp=1_200, out=100)
        app._refresh_status_dashboard()
        rendered = str(app.query_one("#status_usage", Static).render())

    assert "1.3k" in rendered  # 1200 + 100 total, compact
    assert "Requests: 1" in rendered
    assert "Session:" in rendered


@pytest.mark.asyncio
async def test_activity_changes_do_not_recount_unchanged_usage(tmp_path, monkeypatch):
    app = _build_app(tmp_path, monkeypatch)
    ledger = app._usage_ledger
    async with app.run_test():
        for _ in range(512):
            _settle(ledger, inp=12, out=3)
        app._refresh_status_dashboard()
        before = str(app._status_usage.render())
        assert "Requests: 512" in before

        snapshot = Mock(wraps=ledger.snapshot)
        monkeypatch.setattr(ledger, "snapshot", snapshot)
        for index in range(20):
            activity = f"Phase {index}"
            app._set_status_activity(activity)
            assert activity in str(app._status_dashboard.render())
            assert str(app._status_usage.render()) == before

        snapshot.assert_not_called()


def test_usage_card_updates_snapshot_by_revision_and_ledger_identity(tmp_path, monkeypatch):
    app = _build_app(tmp_path, monkeypatch)
    ledger = app._usage_ledger
    assert app._usage_summary_lines() == "Usage · None yet"
    request = ledger.begin("openrouter", "m")
    ledger.record_observation(
        request,
        UsageObservation(
            "openrouter",
            "m",
            input_tokens=12,
            output_tokens=3,
            cost=reported_cost("openrouter", {"cost": "0.25"}),
        ),
    )
    ledger.record_failure(request, "boom")
    partial = app._usage_summary_lines()
    assert "Session: [bold]15[/bold] tokens" in partial
    assert "(partial)" in partial and "1 failed" in partial
    assert "Cost: USD 0.25 (recorded)" in partial

    ledger.record_observation(
        request,
        UsageObservation(
            "openrouter",
            "m",
            input_tokens=20,
            output_tokens=5,
            complete=True,
            cost=reported_cost("openrouter", {"cost": "0.5"}),
        ),
    )
    settled = app._usage_summary_lines()
    assert "Session: [bold]25[/bold] tokens" in settled
    assert "(partial)" not in settled and "1 failed" in settled
    assert "Cost: USD 0.5 (recorded)" in settled

    app.session = replace(app.session, session_id="resumed", usage={"total_tokens": 100, "requests": 3})
    resumed = app._usage_summary_lines()
    assert "Session: [bold]125[/bold] tokens" in resumed
    assert "Requests: 4" in resumed

    replacement = UsageLedger()
    _settle(replacement, inp=30, out=10)
    _settle(replacement, inp=60, out=20)
    assert replacement.revision == ledger.revision
    app._usage_ledger = replacement
    switched = app._usage_summary_lines()
    assert "Session: [bold]220[/bold] tokens" in switched
    assert "Requests: 5" in switched and "failed" not in switched


def test_format_token_count_boundaries(tmp_path, monkeypatch):
    app = _build_app(tmp_path, monkeypatch)
    assert app._format_token_count(999) == "999"
    assert app._format_token_count(1_200) == "1.2k"
    assert app._format_token_count(2_000_000) == "2M"


@pytest.mark.parametrize(
    "baseline",
    [
        {"requests": 1},
        {"failed": 1},
        {"total_tokens": 12},
        {"input_tokens": 12},
        {"output_tokens": 12},
        {"cache_read_input_tokens": 12},
        {"cache_write_input_tokens": 12},
        {"reasoning_output_tokens": 12},
        {"coverage": {"pre_accounting_turns": 1}},
    ],
)
def test_restored_usage_never_hides_recorded_activity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, baseline: dict
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    app.session.usage = baseline
    card = app._usage_summary_lines()
    assert "Session:" in card
    assert "Requests:" in card
    assert "None yet" not in card
    if "coverage" in baseline:
        assert "(partial)" in card
    if "failed" in baseline:
        assert "1 failed" in card


@pytest.mark.parametrize("outcome", ["open", "failed", "unreported", "zero"])
def test_live_request_without_tokens_still_has_full_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    request_id = app._usage_ledger.begin("anthropic", "m")
    if outcome == "failed":
        app._usage_ledger.record_failure(request_id, "boom")
    elif outcome != "open":
        metadata = {} if outcome == "unreported" else {"input_tokens": 0, "output_tokens": 0}
        app._usage_ledger.record_response(request_id, normalize_usage(metadata, "anthropic", "m"))
    card = app._usage_summary_lines()
    assert "Session: [bold]0[/bold] tokens" in card
    assert "Requests: 1" in card
    if outcome == "failed":
        assert "1 failed" in card


@pytest.mark.asyncio
async def test_status_dashboard_refresh_skips_unchanged_cards_and_updates_only_changed_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_app(tmp_path, monkeypatch)
    async with app.run_test() as pilot:
        await wait_for_layout(pilot, app._startup_complete.is_set)
        app._refresh_status_dashboard()
        await pilot.pause()

        cards = {
            "session": app._status_session,
            "dashboard": app._status_dashboard,
            "usage": app._status_usage,
        }
        calls: dict[str, int] = {name: 0 for name in cards}

        for name, widget in cards.items():
            original_update = widget.update

            def _wrap(content="", *, layout=True, _name=name, _orig=original_update):
                calls[_name] += 1
                return _orig(content, layout=layout)

            monkeypatch.setattr(widget, "update", _wrap)

        app.screen._layout_widgets.clear()
        app._refresh_status_dashboard()
        assert calls == {"session": 0, "dashboard": 0, "usage": 0}
        assert not any(widget in app.screen._layout_widgets for widget in cards.values())

        # Updating usage touches only the usage card and clears its empty-state class.
        usage_section = app.query_one("#status_usage_section")
        assert usage_section.has_class("empty-state")
        _settle(app._usage_ledger, inp=500, out=100)
        app._refresh_status_dashboard()
        assert calls == {"session": 0, "dashboard": 0, "usage": 1}
        assert not usage_section.has_class("empty-state")

        # Updating session title touches only the session card.
        app.session.title = "Renamed Session"
        app._refresh_status_dashboard()
        assert calls == {"session": 1, "dashboard": 0, "usage": 1}

        # Updating activity touches only the status dashboard card.
        app._set_status_activity("Running tests")
        assert calls == {"session": 1, "dashboard": 1, "usage": 1}
