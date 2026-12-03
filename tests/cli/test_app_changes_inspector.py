import asyncio
import subprocess
import time
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
from textual.widgets import TextArea

from kolega_code.events import AgentEvent
from kolega_code.cli.tui.widgets import ChatComposer

from ._app_test_utils import (
    _build_sub_agent_test_app,
    _sub_agent_event,
    renderable_text,
    settle_changes_inspector,
    wait_for_layout,
    wait_for_session_diff_baseline,
)


pytestmark = pytest.mark.usefixtures("hermetic_git_config")


def _git(project: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=project, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def _init_git_project(project: Path) -> None:
    # Pin the initial branch: without a global init.defaultBranch (as on CI) git
    # would name it "master" and branch assertions would depend on the machine.
    _git(project, "init", "-b", "main")
    _git(project, "config", "user.email", "test@example.com")
    _git(project, "config", "user.name", "Test User")
    (project / "src").mkdir(exist_ok=True)
    (project / "src" / "a.py").write_text("old a\n", encoding="utf-8")
    (project / "src" / "b.py").write_text("old b\n", encoding="utf-8")
    _git(project, "add", ".")
    _git(project, "commit", "-m", "initial")


def _binding_keys(bindings) -> set[str]:
    keys: set[str] = set()
    for binding in bindings:
        for key in str(getattr(binding, "key", "")).split(","):
            if key.strip():
                keys.add(key.strip())
    return keys


def _preview(path: str, *, tool_call_id: str = "t1", tool_name: str = "edit") -> dict:
    return {
        "tool_call_id": tool_call_id,
        "tool_name": tool_name,
        "kind": "diff",
        "path": path,
        "language": "python",
        "lines": [["meta", "@@ -1 +1 @@"], ["del", "-old"], ["add", "+new"]],
        "more": 0,
        "adds": 1,
        "dels": 1,
    }


def _file_edit_preview_event(path: str, *, tool_call_id: str = "t1", sub_agent_info: dict | None = None) -> AgentEvent:
    return AgentEvent(
        event_type="file_edit_preview",
        sender="coder",
        content=_preview(path, tool_call_id=tool_call_id),
        sub_agent_info=sub_agent_info,
    )


def test_changes_hotkey_uses_ctrl_r_without_known_composer_conflict() -> None:
    from textual.binding import Binding

    from kolega_code.cli.app import KolegaCodeApp

    app_bindings = {binding.action: binding for binding in KolegaCodeApp.BINDINGS if isinstance(binding, Binding)}
    assert app_bindings["open_changes"].key == "ctrl+r"
    assert app_bindings["open_changes"].key_display == "Ctrl+R"

    assert "ctrl+r" not in _binding_keys(TextArea.BINDINGS)
    assert "ctrl+r" not in _binding_keys(ChatComposer.BINDINGS)
    # Keep Ctrl+D free for the composer/TextArea delete-right behavior.
    assert "ctrl+d" in _binding_keys(TextArea.BINDINGS)


@pytest.mark.asyncio
async def test_main_agent_preview_is_recorded_and_still_attaches_inline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_sub_agent_test_app(tmp_path, monkeypatch)

    async with app.run_test():
        app._render_event(
            AgentEvent(
                event_type="chat_message",
                sender="coder",
                content={
                    "message_type": "tool_call",
                    "tool_call_id": "t1",
                    "tool_name": "edit",
                    "text": "Editing src/a.py",
                },
            )
        )
        app._render_event(_file_edit_preview_event("src/a.py", tool_call_id="t1"))

        assert len(app._session_file_changes) == 1
        change = app._session_file_changes[0]
        assert change.path == "src/a.py"
        assert change.tool_call_id == "t1"
        assert change.source_label == "Agent"

        entry = app._tool_entries["t1"]
        assert entry.edit_preview is not None
        assert entry.edit_preview["path"] == "src/a.py"


@pytest.mark.asyncio
async def test_sub_agent_preview_is_recorded_and_attached_to_trajectory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_sub_agent_test_app(tmp_path, monkeypatch)

    async with app.run_test():
        app._render_event(
            _sub_agent_event(
                message_type="tool_call",
                text="Editing",
                tool_description="edit",
                tool_call_id="t1",
            )
        )
        sub_info = {
            "agent_id": "agent-1",
            "agent_name": "general-agent",
            "task": "inspect sessions",
            "parent_tool_call_id": "tc-1",
            "conversation_id": None,
            "depth": 1,
        }
        app._render_event(_file_edit_preview_event("src/sub.py", tool_call_id="t1", sub_agent_info=sub_info))

        assert len(app._session_file_changes) == 1
        change = app._session_file_changes[0]
        assert change.path == "src/sub.py"
        assert change.source_label == "Sub-agent general-agent #1"

        activity = app._sub_agent_activities["agent-1"]
        step = activity.tool_steps["t1"]
        assert step.edit_preview is not None
        assert step.edit_preview["path"] == "src/sub.py"


@pytest.mark.asyncio
async def test_preview_paths_are_active_root_relative_and_delayed_old_root_events_are_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = _build_sub_agent_test_app(tmp_path, monkeypatch)

    async with app.run_test():
        app._render_event(_file_edit_preview_event(str(app.active_project_path / "src" / "absolute.py")))
        delayed_content = _preview("src/delayed.py", tool_call_id="t2")
        delayed_content["workspace_root"] = str(tmp_path / "old-worktree")
        app._render_event(
            AgentEvent(
                event_type="file_edit_preview",
                sender="coder",
                content=delayed_content,
            )
        )

        assert [change.path for change in app._session_file_changes] == ["src/absolute.py"]


@pytest.mark.asyncio
async def test_changes_inspector_opens_and_renders_git_shell_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kolega_code.cli.tui.changes_screen import ChangesInspectorScreen

    app = _build_sub_agent_test_app(tmp_path, monkeypatch)
    _init_git_project(app.project_path)

    async with app.run_test() as pilot:
        # The baseline is captured by a startup worker; wait for it before editing, or the
        # baseline can already contain these edits and the net diff comes back empty.
        await wait_for_session_diff_baseline(app)
        (app.project_path / "src" / "a.py").write_text("new a\n", encoding="utf-8")
        (app.project_path / "src" / "b.py").unlink()

        app.action_open_changes()
        await settle_changes_inspector(app, pilot)

        assert isinstance(app._changes_inspector, ChangesInspectorScreen)
        screen = app._changes_inspector
        assert len(screen._rows) == 2
        assert {change.path: change.status for change in app._session_diff_files} == {
            "src/a.py": "modified",
            "src/b.py": "deleted",
        }
        assert screen._selected_path in {"src/a.py", "src/b.py"}
        assert "net" in screen._preview_widgets


@pytest.mark.asyncio
async def test_changes_selection_updates_only_old_and_new_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from textual.widgets import Static

    from kolega_code.cli.tui.changes_screen import ChangeFileRosterRow, ChangesInspectorScreen
    from kolega_code.cli.tui.session_diff import SessionDiffFile

    app = _build_sub_agent_test_app(tmp_path, monkeypatch)
    paths = [f"src/file-{i:03}.py" for i in range(512)]
    diffs = [SessionDiffFile(path, "modified", None, adds=1, dels=1) for path in paths]

    async with app.run_test(size=(100, 30)) as pilot:
        app._session_diff_files = diffs
        screen = app._changes_inspector = ChangesInspectorScreen(app, paths[-1])
        await app.push_screen(screen)
        clicked = screen._rows[paths[1]]
        await wait_for_layout(pilot, lambda: clicked.region.width > 0 and clicked.region.height > 0)

        with patch.object(
            ChangeFileRosterRow, "update", autospec=True, side_effect=ChangeFileRosterRow.update
        ) as update:
            await pilot.press("down")  # Wrap from the last file to the first.
            wrapped = [call.args[0].path for call in update.call_args_list]
            update.reset_mock()

            assert await pilot.click(clicked, offset=(1, 0))
            click_updates = [call.args[0].path for call in update.call_args_list]
            update.reset_mock()

            for _ in range(19):
                screen.action_next_file()
            moved = [call.args[0].path for call in update.call_args_list]

        assert len(wrapped) + len(moved) == 40
        assert set(wrapped) == {paths[-1], paths[0]}
        assert len(click_updates) == 2 and set(click_updates) == {paths[0], paths[1]}
        assert moved == [path for old, new in zip(paths[1:20], paths[2:21]) for path in (old, new)]
        assert [path for path, row in screen._rows.items() if str(row.content).startswith("> ")] == [paths[20]]
        assert paths[20] in str(screen.query_one("#changes_header", Static).content)
        assert "net" in screen._preview_widgets

        screen.action_toggle_follow()
        unselected = screen._rows[paths[-2]]
        app._session_diff_files = [*diffs[:-2], replace(diffs[-2], adds=7), diffs[-1]]
        app._invalidate_changes_detail()
        await wait_for_layout(pilot, lambda: "+7 -1" in str(unselected.content))
        assert not str(unselected.content).startswith("> ")
        assert screen._rows[paths[-2]] is unselected


@pytest.mark.asyncio
async def test_changes_inspector_flags_files_rewind_cannot_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from textual.widgets import Static

    from kolega_code.cli import messages as cli_messages
    from kolega_code.cli.tui import session_diff

    monkeypatch.setattr(session_diff, "MAX_RETAINED_BYTES", 1024)
    app = _build_sub_agent_test_app(tmp_path, monkeypatch)
    _init_git_project(app.project_path)
    notes = app.project_path / "notes.log"
    notes.write_text("entry\n" * 400, encoding="utf-8")

    async with app.run_test() as pilot:
        await wait_for_session_diff_baseline(app)
        tracker = app._session_diff_tracker
        assert tracker is not None
        assert tracker._store is not None
        spool = tracker._store.path
        assert spool.parent == app.store.root / session_diff.SPOOL_DIRNAME

        notes.write_text("rewritten\n" * 400, encoding="utf-8")
        (app.project_path / "src" / "a.py").write_text("new a\n", encoding="utf-8")
        app.action_open_changes("notes.log")
        await settle_changes_inspector(app, pilot)

        screen = app._changes_inspector
        assert screen is not None
        by_path = {change.path: change for change in app._session_diff_files}
        assert by_path["notes.log"].unrestorable == session_diff.TOO_LARGE_TO_COPY
        assert by_path["src/a.py"].unrestorable == ""
        assert "can't rewind" in screen._roster_row(by_path["notes.log"], selected=True).plain
        assert "can't rewind" not in screen._roster_row(by_path["src/a.py"], selected=False).plain
        body = renderable_text(screen._net_diff_renderable(by_path["notes.log"]))
        assert cli_messages.CHANGES_UNRESTORABLE_FILE.format(reason=session_diff.TOO_LARGE_TO_COPY) in body
        scope_text = str(screen.query_one("#changes_scope", Static).render())
        assert cli_messages.CHANGES_UNRESTORABLE_COUNT.format(count=1) in scope_text
        assert spool.is_dir()

    deadline = time.monotonic() + 10
    while spool.exists() and time.monotonic() < deadline:
        await asyncio.sleep(0.02)
    assert not spool.exists()


@pytest.mark.asyncio
async def test_changes_inspector_header_owns_path_and_counts_body_is_just_diff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from textual.widgets import Static

    app = _build_sub_agent_test_app(tmp_path, monkeypatch)
    _init_git_project(app.project_path)

    async with app.run_test() as pilot:
        (app.project_path / "src" / "a.py").write_text("new a\n", encoding="utf-8")
        app.action_open_changes("src/a.py")
        await settle_changes_inspector(app, pilot)

        screen = app._changes_inspector
        assert screen is not None
        change = screen._diff_for_path("src/a.py")
        assert change is not None

        body_text = renderable_text(screen._net_diff_renderable(change))
        assert "src/a.py" not in body_text
        assert "+1 -1" not in body_text
        assert "-old a" in body_text
        assert "+new a" in body_text

        header = screen.query_one("#changes_header", Static)

        def header_styles() -> set[str]:
            return {str(span.style) for span in getattr(header.render(), "spans", [])}

        def header_ready() -> bool:
            styles = header_styles()
            return any("green" in style for style in styles) and any("red" in style for style in styles)

        # The header repaints in the flush that follows the diff refresh, so a
        # widget read right after the settle helper can still hold the mount-time
        # empty message; CI run 38239463733 hit that on Python 3.11 (attempt 2 on
        # the same commit passed).
        await wait_for_layout(pilot, header_ready)
        spans = header_styles()
        assert any("green" in style for style in spans)
        assert any("red" in style for style in spans)


@pytest.mark.asyncio
async def test_git_project_opens_empty_changes_inspector_when_no_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kolega_code.cli import messages as cli_messages
    from textual.widgets import Static

    app = _build_sub_agent_test_app(tmp_path, monkeypatch)
    _init_git_project(app.project_path)

    async with app.run_test() as pilot:
        app.action_open_changes()
        await settle_changes_inspector(app, pilot)

        screen = app._changes_inspector
        assert screen is not None
        assert screen._rows == {}
        assert cli_messages.CHANGES_INSPECTOR_EMPTY in str(screen.query_one("#changes_header", Static).render())
        assert cli_messages.CHANGES_INSPECTOR_EMPTY in str(screen.query_one(".changes-empty", Static).render())


@pytest.mark.asyncio
async def test_non_git_project_disables_changes_inspector(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = _build_sub_agent_test_app(tmp_path, monkeypatch)

    async with app.run_test():
        assert app._session_diff_tracker is None
        assert app.check_action("open_changes", ()) is False
        app.action_open_changes()
        assert app._changes_inspector is None


def _scope(**overrides):
    from kolega_code.cli.tui.session_diff import DiffScope

    fields = {
        "root_label": "a",
        "root_path": "/repo/.kolega/worktrees/a",
        "branch": "feat-a",
        "linked_worktree": True,
    }
    fields.update(overrides)
    return DiffScope(**fields)


@pytest.mark.asyncio
async def test_changes_scope_line_reports_branch_and_baseline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kolega_code.cli import messages as cli_messages
    from textual.widgets import Static

    app = _build_sub_agent_test_app(tmp_path, monkeypatch)
    _init_git_project(app.project_path)

    async with app.run_test() as pilot:
        (app.project_path / "src" / "a.py").write_text("new a\n", encoding="utf-8")
        app.action_open_changes()
        await settle_changes_inspector(app, pilot)

        screen = app._changes_inspector
        assert screen is not None
        scope = app._session_diff_scope
        assert scope is not None
        assert scope.branch == "main"
        assert scope.linked_worktree is False

        text = str(screen.query_one("#changes_scope", Static).render())
        assert cli_messages.CHANGES_SCOPE_BRANCH.format(branch=scope.branch) in text
        assert f"Baseline: {cli_messages.CHANGES_BASELINE_SESSION_START}" in text
        # Nothing was hidden, so neither history note should appear.
        assert cli_messages.CHANGES_HISTORY_MOVED not in text
        assert cli_messages.CHANGES_HISTORY_UNTRACKED not in text


@pytest.mark.asyncio
async def test_changes_scope_line_reports_worktree_and_history_note(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kolega_code.cli import messages as cli_messages
    from textual.widgets import Static

    app = _build_sub_agent_test_app(tmp_path, monkeypatch)
    _init_git_project(app.project_path)

    async with app.run_test() as pilot:
        (app.project_path / "src" / "a.py").write_text("new a\n", encoding="utf-8")
        app.action_open_changes()
        await settle_changes_inspector(app, pilot)

        screen = app._changes_inspector
        assert screen is not None
        app._session_diff_scope = _scope(history_moved=True)
        screen._refresh_scope()

        text = str(screen.query_one("#changes_scope", Static).render())
        assert "Worktree: a (feat-a)" in text
        assert cli_messages.CHANGES_HISTORY_MOVED in text


@pytest.mark.asyncio
async def test_history_untracked_note_only_for_git_backed_scopes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kolega_code.cli import messages as cli_messages

    app = _build_sub_agent_test_app(tmp_path, monkeypatch)

    async with app.run_test():
        app._session_diff_scope = _scope(history_tracked=False)
        assert app._changes_history_note() == cli_messages.CHANGES_HISTORY_UNTRACKED

        # A non-git project has no commits to report on at all.
        app._session_diff_scope = _scope(root_label="project", branch="", linked_worktree=False, history_tracked=False)
        assert app._changes_history_note() == ""
        assert app._changes_scope_label() == ""


@pytest.mark.asyncio
async def test_copy_selected_changes_includes_net_diff_lines(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = _build_sub_agent_test_app(tmp_path, monkeypatch)
    _init_git_project(app.project_path)
    copied: list[str] = []
    monkeypatch.setattr(app, "copy_to_clipboard", lambda text: copied.append(text))

    async with app.run_test() as pilot:
        (app.project_path / "src" / "a.py").write_text("new a\n", encoding="utf-8")
        app._render_event(_file_edit_preview_event("src/a.py", tool_call_id="a1"))
        app.action_open_changes("src/a.py")
        await settle_changes_inspector(app, pilot)

        screen = app._changes_inspector
        assert screen is not None
        screen.action_copy_changes()

        assert copied
        text = copied[0]
        assert "Changes for src/a.py" in text
        assert "Status: modified" in text
        assert "+1 -1" in text
        assert "-old a" in text
        assert "+new a" in text
        assert "Captured edit events:" not in text
        assert "#1 Agent · edit · a1" not in text


@pytest.mark.asyncio
async def test_copy_selected_changes_identifies_the_worktree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = _build_sub_agent_test_app(tmp_path, monkeypatch)
    _init_git_project(app.project_path)
    copied: list[str] = []
    monkeypatch.setattr(app, "copy_to_clipboard", lambda text: copied.append(text))

    async with app.run_test() as pilot:
        (app.project_path / "src" / "a.py").write_text("new a\n", encoding="utf-8")
        app.action_open_changes("src/a.py")
        await settle_changes_inspector(app, pilot)

        screen = app._changes_inspector
        assert screen is not None
        app._session_diff_scope = _scope()
        screen.action_copy_changes()

        assert copied
        assert "Worktree: a (feat-a)" in copied[0]
