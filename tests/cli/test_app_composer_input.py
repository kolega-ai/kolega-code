# ruff: noqa: F401,F811,E402
from pathlib import Path
import asyncio
import json
import time

import pytest

from kolega_code.cli import messages
from kolega_code.cli.tui import state as tui_state

from kolega_code.config import ModelProvider
from kolega_code.llm.exceptions import (
    LLMBillingError,
    LLMAuthenticationError,
    LLMContextWindowExceededError,
    LLMError,
    LLMInternalServerError,
)
from kolega_code.llm.models import Message, TextBlock, ToolCall, ToolResult
from kolega_code.events import AgentEvent
from kolega_code.agent.prompt_provider import AgentMode
from kolega_code.cli.config import build_agent_config, config_summary
from kolega_code.cli.provider_registry import (
    DEEPSEEK_DEFAULT_MODEL,
    MOONSHOT_K26_MODEL,
    UI_DEFAULT_MODEL,
    UI_DEFAULT_PROVIDER,
)
from kolega_code.cli.session_store import SessionStore
from kolega_code.cli.settings import CliSettings, SettingsStore

from ._app_test_utils import (
    FakeCoderAgent,
    _build_mention_test_app,
    _build_sub_agent_test_app,
    _sub_agent_context_event,
    _sub_agent_entries,
    _sub_agent_event,
    _workflow_event,
    build_test_config,
    extension_by_name,
    first_text_styles,
    install_fake_agents,
    question_payload,
    renderable_text,
)


async def _pause_until(pilot, condition, timeout: float = 10.0) -> None:
    """Pause the pilot until ``condition()`` holds or the deadline passes.

    Worker teardown needs an unbounded number of message-pump turns on a
    loaded runner, so waits are wall-clock deadlines, not iteration counts.
    """
    deadline = time.monotonic() + timeout
    while not condition() and time.monotonic() < deadline:
        await pilot.pause()


@pytest.mark.asyncio
async def test_textual_app_composer_shift_enter_inserts_line_break_and_enter_submits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("textual")

    from kolega_code.cli.app import KolegaCodeApp
    from kolega_code.cli.tui.widgets import ChatComposer

    install_fake_agents(monkeypatch)

    project = tmp_path / "project"
    project.mkdir()
    config = build_test_config(project)
    store = SessionStore(tmp_path / "state")
    session = store.create(project, "code", config_summary(config))
    app = KolegaCodeApp(project_path=project, config=config, mode="code", store=store, session=session)

    async with app.run_test() as pilot:
        composer = app.query_one("#composer", ChatComposer)
        composer.focus()

        await pilot.press("h", "i")
        await pilot.press("shift+enter")
        await pilot.press("t", "h", "e", "r", "e")
        assert composer.text == "hi\nthere"

        await pilot.press("enter")
        await pilot.pause()

        assert app.agent is not None
        assert getattr(app.agent, "messages") == ["hi\nthere"]
        assert composer.text == ""
        user_entries = [entry for entry in app.conversation_entries if entry.kind == "user"]
        assert user_entries[-1].content == "hi\nthere"


@pytest.mark.asyncio
async def test_textual_app_composer_ctrl_enter_still_inserts_line_break(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("textual")

    from kolega_code.cli.app import KolegaCodeApp
    from kolega_code.cli.tui.widgets import ChatComposer

    install_fake_agents(monkeypatch)

    project = tmp_path / "project"
    project.mkdir()
    config = build_test_config(project)
    store = SessionStore(tmp_path / "state")
    session = store.create(project, "code", config_summary(config))
    app = KolegaCodeApp(project_path=project, config=config, mode="code", store=store, session=session)

    async with app.run_test() as pilot:
        composer = app.query_one("#composer", ChatComposer)
        composer.focus()

        await pilot.press("h", "i")
        await pilot.press("ctrl+enter")
        await pilot.press("t", "h", "e", "r", "e")

        assert composer.text == "hi\nthere"


@pytest.mark.asyncio
async def test_textual_app_composer_repeated_ctrl_u_clears_multiline_draft(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("textual")

    from kolega_code.cli.tui.widgets import ChatComposer

    app = _build_mention_test_app(tmp_path, monkeypatch)

    async with app.run_test() as pilot:
        composer = app.query_one("#composer", ChatComposer)
        composer.focus()
        composer.load_text("one\ntwo\nthree")
        composer.move_cursor(composer.document.end, record_width=False)

        await pilot.press("ctrl+u", "ctrl+u", "ctrl+u")

        assert composer.text == ""
        assert composer.cursor_location == (0, 0)


@pytest.mark.asyncio
async def test_textual_app_composer_ctrl_u_preserves_within_line_behavior(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("textual")

    from kolega_code.cli.tui.widgets import ChatComposer

    app = _build_mention_test_app(tmp_path, monkeypatch)

    async with app.run_test() as pilot:
        composer = app.query_one("#composer", ChatComposer)
        composer.focus()

        composer.load_text("abc def")
        composer.move_cursor(composer.document.end, record_width=False)
        await pilot.press("ctrl+u")
        assert composer.text == ""
        assert composer.cursor_location == (0, 0)

        composer.load_text("one\ntwo\nthree")
        composer.move_cursor((1, 2), record_width=False)
        await pilot.press("ctrl+u")
        assert composer.text == "one\no\nthree"
        assert composer.cursor_location == (1, 0)


@pytest.mark.asyncio
async def test_textual_app_composer_ctrl_u_boundaries_and_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("textual")

    from kolega_code.cli.tui.widgets import ChatComposer

    app = _build_mention_test_app(tmp_path, monkeypatch)

    async with app.run_test() as pilot:
        composer = app.query_one("#composer", ChatComposer)
        composer.focus()

        composer.load_text("abc")
        composer.move_cursor((0, 0), record_width=False)
        await pilot.press("ctrl+u")
        assert composer.text == "abc"
        assert composer.cursor_location == (0, 0)

        composer.load_text("one\ntwo")
        composer.selection = composer.selection.__class__((0, 1), (0, 3))
        await pilot.press("ctrl+u")
        assert composer.text == "o\ntwo"
        assert composer.cursor_location == (0, 1)


@pytest.mark.asyncio
async def test_textual_app_composer_ctrl_l_selects_all_and_backspace_clears_draft(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("textual")

    from kolega_code.cli.tui.widgets import ChatComposer

    app = _build_mention_test_app(tmp_path, monkeypatch)

    async with app.run_test() as pilot:
        composer = app.query_one("#composer", ChatComposer)
        composer.focus()
        draft = "one\ntwo\nthree"
        composer.load_text(draft)
        composer.move_cursor(composer.document.end, record_width=False)

        await pilot.press("ctrl+l")

        assert composer.selected_text == draft
        assert composer.selection.start == (0, 0)
        assert composer.selection.end == composer.document.end

        await pilot.press("backspace")

        assert composer.text == ""
        assert composer.cursor_location == (0, 0)


@pytest.mark.asyncio
async def test_textual_app_composer_cmd_a_selects_all_and_backspace_clears_draft(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("textual")

    from kolega_code.cli.tui.widgets import ChatComposer

    app = _build_mention_test_app(tmp_path, monkeypatch)

    async with app.run_test() as pilot:
        composer = app.query_one("#composer", ChatComposer)
        composer.focus()
        draft = "one\ntwo\nthree"
        composer.load_text(draft)
        composer.move_cursor(composer.document.end, record_width=False)

        await pilot.press("super+a")

        assert composer.selected_text == draft
        assert composer.selection.start == (0, 0)
        assert composer.selection.end == composer.document.end

        await pilot.press("backspace")

        assert composer.text == ""
        assert composer.cursor_location == (0, 0)


@pytest.mark.asyncio
async def test_textual_app_composer_ctrl_a_still_moves_to_start_of_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("textual")

    from kolega_code.cli.tui.widgets import ChatComposer

    app = _build_mention_test_app(tmp_path, monkeypatch)

    async with app.run_test() as pilot:
        composer = app.query_one("#composer", ChatComposer)
        composer.focus()
        composer.load_text("one\ntwo\nthree")
        composer.move_cursor((1, 2), record_width=False)

        await pilot.press("ctrl+a")

        assert composer.cursor_location == (1, 0)
        assert composer.selected_text == ""
        assert composer.text == "one\ntwo\nthree"


@pytest.mark.asyncio
async def test_textual_app_composer_preserves_multiline_paste(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("textual")

    from textual import events

    from kolega_code.cli.app import KolegaCodeApp
    from kolega_code.cli.tui.widgets import ChatComposer

    install_fake_agents(monkeypatch)

    pasted = "line one\n    line two\nline three"
    project = tmp_path / "project"
    project.mkdir()
    config = build_test_config(project)
    store = SessionStore(tmp_path / "state")
    session = store.create(project, "code", config_summary(config))
    app = KolegaCodeApp(project_path=project, config=config, mode="code", store=store, session=session)

    async with app.run_test():
        composer = app.query_one("#composer", ChatComposer)
        composer.focus()

        await composer._on_paste(events.Paste(pasted))
        assert composer.text == pasted

        await app.on_chat_composer_submitted(ChatComposer.Submitted(composer, composer.text))
        worker = app.agent_worker
        assert worker is not None
        await worker.wait()

        assert app.agent is not None
        assert getattr(app.agent, "messages") == [pasted]
        assert composer.text == ""


@pytest.mark.asyncio
async def test_textual_app_composer_long_cr_separated_paste_does_not_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("textual")

    from textual import events

    from kolega_code.cli.app import KolegaCodeApp
    from kolega_code.cli.tui.widgets import ChatComposer

    install_fake_agents(monkeypatch)

    # macOS Terminal delivers pasted line breaks as carriage returns, not LF.
    # A few thousand chars reproduces the OSError [Errno 63] from GitHub #218.
    pasted = "\r".join("line of text " * 50 for _ in range(30))
    project = tmp_path / "project"
    project.mkdir()
    config = build_test_config(project)
    store = SessionStore(tmp_path / "state")
    session = store.create(project, "code", config_summary(config))
    app = KolegaCodeApp(project_path=project, config=config, mode="code", store=store, session=session)

    async with app.run_test():
        composer = app.query_one("#composer", ChatComposer)
        composer.focus()

        # The custom handler must not raise and must not queue an image attachment.
        await composer.on_paste(events.Paste(pasted))
        assert app._pending_image_attachments == []

        # Text is inserted by the default TextArea handler. TextArea normalizes
        # CR line breaks to LF on insertion, so compare against the normalized form.
        await composer._on_paste(events.Paste(pasted))
        assert composer.text == pasted.replace("\r", "\n")


@pytest.mark.asyncio
async def test_textual_app_composer_long_single_line_paste_does_not_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("textual")

    from textual import events

    from kolega_code.cli.app import KolegaCodeApp
    from kolega_code.cli.tui.widgets import ChatComposer

    install_fake_agents(monkeypatch)

    # A single very long line with no line breaks and no image extension.
    pasted = "x" * 5000
    project = tmp_path / "project"
    project.mkdir()
    config = build_test_config(project)
    store = SessionStore(tmp_path / "state")
    session = store.create(project, "code", config_summary(config))
    app = KolegaCodeApp(project_path=project, config=config, mode="code", store=store, session=session)

    async with app.run_test():
        composer = app.query_one("#composer", ChatComposer)
        composer.focus()

        await composer.on_paste(events.Paste(pasted))
        assert app._pending_image_attachments == []


@pytest.mark.asyncio
async def test_textual_app_composer_paste_image_file_path_still_attaches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("textual")

    from textual import events

    from kolega_code.cli.app import KolegaCodeApp
    from kolega_code.cli.tui.widgets import ChatComposer

    install_fake_agents(monkeypatch)

    png = tmp_path / "shot.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\nfake-image-bytes")

    project = tmp_path / "project"
    project.mkdir()
    config = build_test_config(project)
    store = SessionStore(tmp_path / "state")
    session = store.create(project, "code", config_summary(config))
    app = KolegaCodeApp(project_path=project, config=config, mode="code", store=store, session=session)

    async with app.run_test():
        composer = app.query_one("#composer", ChatComposer)
        composer.focus()

        await composer.on_paste(events.Paste(str(png)))
        assert len(app._pending_image_attachments) == 1
        assert app._pending_image_attachments[0]["path"] == str(png)


@pytest.mark.asyncio
async def test_textual_app_composer_paste_oversized_data_uri_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pasted data-URI over the attach limit is neither attached nor dumped into the composer."""
    import base64

    pytest.importorskip("textual")

    from textual import events

    from kolega_code.cli.app import KolegaCodeApp
    from kolega_code.cli.tui.widgets import ChatComposer
    from kolega_code.utils.images import MAX_IMAGE_BYTES

    install_fake_agents(monkeypatch)

    project = tmp_path / "project"
    project.mkdir()
    config = build_test_config(project)
    store = SessionStore(tmp_path / "state")
    session = store.create(project, "code", config_summary(config))
    app = KolegaCodeApp(project_path=project, config=config, mode="code", store=store, session=session)

    async with app.run_test():
        composer = app.query_one("#composer", ChatComposer)
        composer.focus()
        hints: list[tuple] = []
        app._show_composer_hint = lambda text, tone="warning": hints.append((text, tone))

        # base64 is 4/3 of the raw bytes, so this decodes to just over the limit.
        oversized = "data:image/png;base64," + "A" * (MAX_IMAGE_BYTES * 4 // 3 + 8)
        await composer.on_paste(events.Paste(oversized))

        assert app._pending_image_attachments == []
        assert composer.text == ""
        assert hints and "attach limit" in hints[-1][0]

        fitting = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32).decode("ascii")
        await composer.on_paste(events.Paste(fitting))
        assert [a["path"] for a in app._pending_image_attachments] == ["pasted-data-uri"]


@pytest.mark.asyncio
async def test_textual_app_composer_auto_grows_caps_and_shrinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("textual")

    from kolega_code.cli.tui.widgets import ChatComposer

    app = _build_mention_test_app(tmp_path, monkeypatch)

    async with app.run_test(size=(120, 30)) as pilot:
        composer = app.query_one("#composer", ChatComposer)
        conversation = app.query_one("#conversation")

        initial_conversation_height = conversation.region.height
        assert composer.region.height == 5

        composer.load_text("short draft")
        await pilot.pause()
        assert composer.region.height == 5
        assert conversation.region.height == initial_conversation_height

        composer.load_text("\n".join(f"line {index}" for index in range(6)))
        await pilot.pause()
        assert 5 < composer.region.height < 15
        assert conversation.region.height < initial_conversation_height

        long_draft = "\n".join(f"line {index}" for index in range(50))
        composer.load_text(long_draft)
        await pilot.pause()
        assert composer.region.height == 15
        assert conversation.region.height > 0

        for index in range(20):
            app._add_conversation_entry(
                tui_state.ConversationEntry(
                    kind="agent",
                    content=f"transcript entry {index}\nmore content\nmore content",
                    complete=True,
                )
            )
        # Transcript mounting and scrollbar geometry settle on separate turns.
        await _pause_until(
            pilot,
            lambda: (
                composer.vertical_scrollbar.display
                and conversation.vertical_scrollbar.display
                and composer.vertical_scrollbar.region.x == conversation.vertical_scrollbar.region.x
                and composer.vertical_scrollbar.region.width == conversation.vertical_scrollbar.region.width
            ),
        )
        assert composer.vertical_scrollbar.display is True
        assert conversation.vertical_scrollbar.display is True
        assert composer.vertical_scrollbar.region.x == conversation.vertical_scrollbar.region.x
        assert composer.vertical_scrollbar.region.width == conversation.vertical_scrollbar.region.width

        composer.load_text("")
        await pilot.pause()
        assert composer.region.height == 5
        assert conversation.region.height == initial_conversation_height

        composer.load_text(long_draft)
        await pilot.pause()
        await app.on_chat_composer_submitted(ChatComposer.Submitted(composer, composer.text))
        worker = app.agent_worker
        assert worker is not None
        await worker.wait()
        await pilot.pause()

        assert composer.text == ""
        assert composer.region.height == 5
        assert conversation.region.height > 0


@pytest.mark.asyncio
async def test_textual_app_composer_auto_grows_for_soft_wrapped_long_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("textual")

    from kolega_code.cli.tui.widgets import ChatComposer

    app = _build_mention_test_app(tmp_path, monkeypatch)

    async with app.run_test(size=(60, 30)) as pilot:
        composer = app.query_one("#composer", ChatComposer)

        assert composer.region.height == 5

        composer.load_text("x" * 100)
        await pilot.pause()

        assert composer.virtual_size.height > 3
        assert composer.region.height > 5
        assert composer.region.height <= 15

        composer.load_text("")
        await pilot.pause()
        assert composer.region.height == 5


@pytest.mark.asyncio
async def test_chat_composer_active_slash_query(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("textual")

    from kolega_code.cli.tui.widgets import ChatComposer

    app = _build_mention_test_app(tmp_path, monkeypatch)

    async with app.run_test():
        composer = app.query_one("#composer", ChatComposer)
        composer.focus()

        composer.insert("/")
        assert composer.active_slash_query() == ("", 0, 1)

        composer.insert("mod")
        assert composer.active_slash_query() == ("mod", 0, 4)

        composer.load_text("")
        composer.insert("  /he")
        assert composer.active_slash_query() == ("he", 2, 5)

        composer.load_text("")
        composer.insert("hello /he")
        assert composer.active_slash_query() is None

        composer.load_text("")
        composer.insert("/model kimi")
        assert composer.active_slash_query() is None


@pytest.mark.asyncio
async def test_textual_app_queues_multiple_active_turn_messages_fifo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("textual")

    from kolega_code.cli.app import KolegaCodeApp
    from kolega_code.cli.tui.widgets import ChatComposer

    first_started = asyncio.Event()
    release_first = asyncio.Event()

    class _GatedCoderAgent(FakeCoderAgent):
        async def process_message_stream(self, message, attachments=None):
            self.messages.append(message)
            first_started.set()
            await release_first.wait()
            yield {"type": "response", "content": "first done", "complete": True, "uuid": "response-1"}

    install_fake_agents(monkeypatch, coder_cls=_GatedCoderAgent)

    project = tmp_path / "project"
    project.mkdir()
    config = build_test_config(project)
    store = SessionStore(tmp_path / "state")
    session = store.create(project, "code", config_summary(config))
    app = KolegaCodeApp(project_path=project, config=config, mode="code", store=store, session=session)

    async with app.run_test() as pilot:
        composer = app.query_one("#composer", ChatComposer)
        composer.focus()

        composer.load_text("first")
        await app.on_chat_composer_submitted(ChatComposer.Submitted(composer, composer.text))
        first_worker = app.agent_worker
        assert first_worker is not None
        # Turn startup crosses the worker/message-pump boundary; a loaded
        # coverage runner can overrun a tight hang guard without a regression.
        await asyncio.wait_for(first_started.wait(), timeout=10)

        composer.load_text("second")
        await app.on_chat_composer_submitted(ChatComposer.Submitted(composer, composer.text))
        composer.load_text("third")
        await app.on_chat_composer_submitted(ChatComposer.Submitted(composer, composer.text))
        await pilot.pause()

        assert [item.text for item in app._queued_messages] == ["second", "third"]
        assert not [entry for entry in app.conversation_entries if entry.content in {"second", "third"}]
        assert not [entry for entry in app.conversation_entries if entry.kind == "queued"]
        queued_panel = app.query_one("#queued_messages")
        assert queued_panel.display is True
        queued_text = renderable_text(queued_panel.render())
        assert "second" in queued_text
        assert "third" in queued_text

        release_first.set()
        await first_worker.wait()
        await _pause_until(
            pilot,
            lambda: (
                app.agent is not None
                and getattr(app.agent, "messages") == ["first", "second", "third"]
                and app.agent_worker is None
            ),
        )
        if app.agent_worker is not None:
            await app.agent_worker.wait()
        await pilot.pause()

        assert app.agent is not None
        assert getattr(app.agent, "messages") == ["first", "second", "third"]
        assert [entry.kind for entry in app.conversation_entries if entry.content in {"second", "third"}] == [
            "user",
            "user",
        ]
        user_contents = [entry.content for entry in app.conversation_entries if entry.kind == "user"]
        assert user_contents.count("second") == 1
        assert user_contents.count("third") == 1


@pytest.mark.asyncio
async def test_textual_app_queue_clear_command_discards_active_turn_followups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("textual")

    from kolega_code.cli.app import KolegaCodeApp
    from kolega_code.cli.tui.widgets import ChatComposer

    first_started = asyncio.Event()
    release_first = asyncio.Event()

    class _GatedCoderAgent(FakeCoderAgent):
        async def process_message_stream(self, message, attachments=None):
            self.messages.append(message)
            first_started.set()
            await release_first.wait()
            yield {"type": "response", "content": "first done", "complete": True, "uuid": "response-1"}

    install_fake_agents(monkeypatch, coder_cls=_GatedCoderAgent)

    project = tmp_path / "project"
    project.mkdir()
    config = build_test_config(project)
    store = SessionStore(tmp_path / "state")
    session = store.create(project, "code", config_summary(config))
    app = KolegaCodeApp(project_path=project, config=config, mode="code", store=store, session=session)

    async with app.run_test() as pilot:
        composer = app.query_one("#composer", ChatComposer)
        composer.focus()

        composer.load_text("first")
        await app.on_chat_composer_submitted(ChatComposer.Submitted(composer, composer.text))
        first_worker = app.agent_worker
        assert first_worker is not None
        await asyncio.wait_for(first_started.wait(), timeout=10)

        for text in ("second", "third"):
            composer.load_text(text)
            await app.on_chat_composer_submitted(ChatComposer.Submitted(composer, composer.text))
        assert len(app._queued_messages) == 2
        assert not [entry for entry in app.conversation_entries if entry.content in {"second", "third"}]
        assert not [entry for entry in app.conversation_entries if entry.kind == "queued"]

        composer.load_text("/queue-clear")
        await app.on_chat_composer_submitted(ChatComposer.Submitted(composer, composer.text))
        assert app._queued_messages == []

        release_first.set()
        await first_worker.wait()
        await pilot.pause()
        if app.agent_worker is not None:
            await app.agent_worker.wait()

        assert app.agent is not None
        assert getattr(app.agent, "messages") == ["first"]
        assert app.query_one("#queued_messages").display is False
        assert not [entry for entry in app.conversation_entries if entry.content in {"second", "third"}]
        assert any(messages.QUEUE_CLEARED.format(count=2) in entry.content for entry in app.conversation_entries)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("draft", "expected_text"),
    [
        ("draft", "second\n\nthird\n\ndraft"),
        ("", "second\n\nthird"),
    ],
)
async def test_textual_app_cancel_restores_queued_followups_to_composer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, draft: str, expected_text: str
) -> None:
    pytest.importorskip("textual")

    from kolega_code.cli.app import KolegaCodeApp
    from kolega_code.cli.tui.widgets import ChatComposer

    first_started = asyncio.Event()

    class _BlockingCoderAgent(FakeCoderAgent):
        async def process_message_stream(self, message, attachments=None):
            first_started.set()
            await asyncio.Event().wait()
            yield {"type": "response", "content": "unreachable", "complete": True, "uuid": "response-1"}

    install_fake_agents(monkeypatch, coder_cls=_BlockingCoderAgent)

    project = tmp_path / "project"
    project.mkdir()
    config = build_test_config(project)
    store = SessionStore(tmp_path / "state")
    session = store.create(project, "code", config_summary(config))
    app = KolegaCodeApp(project_path=project, config=config, mode="code", store=store, session=session)

    async with app.run_test() as pilot:
        composer = app.query_one("#composer", ChatComposer)

        composer.load_text("first")
        await app.on_chat_composer_submitted(ChatComposer.Submitted(composer, composer.text))
        assert app.agent_worker is not None
        await asyncio.wait_for(first_started.wait(), timeout=10)

        for text in ("second", "third"):
            composer.load_text(text)
            await app.on_chat_composer_submitted(ChatComposer.Submitted(composer, composer.text))
        assert [item.text for item in app._queued_messages] == ["second", "third"]
        assert app.query_one("#queued_messages").display is True
        assert not [entry for entry in app.conversation_entries if entry.content in {"second", "third"}]
        assert not [entry for entry in app.conversation_entries if entry.kind == "queued"]

        composer.load_text(draft)
        await pilot.press("escape")
        await _pause_until(pilot, lambda: app.agent_worker is None)

        assert app.agent_worker is None
        assert app._queued_messages == []
        assert app.query_one("#queued_messages").display is False
        assert composer.text == expected_text
        assert not [entry for entry in app.conversation_entries if entry.content in {"second", "third"}]


@pytest.mark.asyncio
async def test_textual_app_queued_message_delivered_mid_turn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("textual")

    from kolega_code.cli.app import KolegaCodeApp
    from kolega_code.cli.tui.widgets import ChatComposer

    turn_started = asyncio.Event()
    reach_boundary = asyncio.Event()
    delivered_ready = asyncio.Event()
    release_finish = asyncio.Event()

    class _ToolBoundaryCoderAgent(FakeCoderAgent):
        """Simulates a turn that hits a tool boundary and pulls queued input."""

        async def process_message_stream(self, message, attachments=None):
            self.messages.append(message)
            turn_started.set()
            await reach_boundary.wait()
            provider = self.queued_input_provider
            assert provider is not None
            inputs = await provider()
            self.delivered = [(item.text, item.attachments) for item in inputs]
            delivered_ready.set()
            await release_finish.wait()
            yield {"type": "response", "content": "done", "complete": True, "uuid": "response-1"}

    install_fake_agents(monkeypatch, coder_cls=_ToolBoundaryCoderAgent)

    project = tmp_path / "project"
    project.mkdir()
    config = build_test_config(project)
    store = SessionStore(tmp_path / "state")
    session = store.create(project, "code", config_summary(config))
    app = KolegaCodeApp(project_path=project, config=config, mode="code", store=store, session=session)

    async with app.run_test() as pilot:
        composer = app.query_one("#composer", ChatComposer)
        composer.focus()

        composer.load_text("first")
        await app.on_chat_composer_submitted(ChatComposer.Submitted(composer, composer.text))
        worker = app.agent_worker
        assert worker is not None
        await asyncio.wait_for(turn_started.wait(), timeout=10)

        composer.load_text("second")
        await app.on_chat_composer_submitted(ChatComposer.Submitted(composer, composer.text))
        await pilot.pause()
        assert [item.text for item in app._queued_messages] == ["second"]
        assert app.query_one("#queued_messages").display is True

        reach_boundary.set()
        await asyncio.wait_for(delivered_ready.wait(), timeout=10)
        await pilot.pause()

        # Mid-turn: the message was handed to the running turn, not a new one.
        assert app.agent_worker is not None
        assert app.agent is not None
        assert getattr(app.agent, "delivered") == [("second", None)]
        assert app._queued_messages == []
        assert app.query_one("#queued_messages").display is False
        second_entries = [entry for entry in app.conversation_entries if entry.content == "second"]
        assert [entry.kind for entry in second_entries] == ["user"]

        release_finish.set()
        await worker.wait()
        await _pause_until(pilot, lambda: app.agent_worker is None)

        # No second turn started for the delivered message.
        assert app.agent_worker is None
        assert getattr(app.agent, "messages") == ["first"]
        user_contents = [entry.content for entry in app.conversation_entries if entry.kind == "user"]
        assert user_contents.count("second") == 1
        assert not [entry for entry in app.conversation_entries if entry.kind == "queued"]


@pytest.mark.asyncio
async def test_textual_app_cancel_restores_only_undelivered(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("textual")

    from kolega_code.cli.app import KolegaCodeApp
    from kolega_code.cli.tui.widgets import ChatComposer

    turn_started = asyncio.Event()
    reach_boundary = asyncio.Event()
    delivered_ready = asyncio.Event()

    class _ToolBoundaryCoderAgent(FakeCoderAgent):
        """Delivers queued input at one boundary, then blocks until cancelled."""

        async def process_message_stream(self, message, attachments=None):
            self.messages.append(message)
            turn_started.set()
            await reach_boundary.wait()
            provider = self.queued_input_provider
            assert provider is not None
            inputs = await provider()
            self.delivered = [item.text for item in inputs]
            delivered_ready.set()
            await asyncio.Event().wait()
            yield {"type": "response", "content": "unreachable", "complete": True, "uuid": "response-1"}

    install_fake_agents(monkeypatch, coder_cls=_ToolBoundaryCoderAgent)

    project = tmp_path / "project"
    project.mkdir()
    config = build_test_config(project)
    store = SessionStore(tmp_path / "state")
    session = store.create(project, "code", config_summary(config))
    app = KolegaCodeApp(project_path=project, config=config, mode="code", store=store, session=session)

    async with app.run_test() as pilot:
        composer = app.query_one("#composer", ChatComposer)
        composer.focus()

        composer.load_text("first")
        await app.on_chat_composer_submitted(ChatComposer.Submitted(composer, composer.text))
        assert app.agent_worker is not None
        await asyncio.wait_for(turn_started.wait(), timeout=10)

        composer.load_text("second")
        await app.on_chat_composer_submitted(ChatComposer.Submitted(composer, composer.text))
        reach_boundary.set()
        await asyncio.wait_for(delivered_ready.wait(), timeout=10)
        await pilot.pause()
        assert app.agent is not None
        assert getattr(app.agent, "delivered") == ["second"]

        composer.load_text("third")
        await app.on_chat_composer_submitted(ChatComposer.Submitted(composer, composer.text))
        assert [item.text for item in app._queued_messages] == ["third"]

        composer.load_text("")
        app.action_cancel_generation()
        await _pause_until(pilot, lambda: app.agent_worker is None)

        # Only the undelivered follow-up returns to the composer; the delivered
        # one stays in the transcript as a user message.
        assert app.agent_worker is None
        assert app._queued_messages == []
        assert composer.text == "third"
        second_entries = [entry for entry in app.conversation_entries if entry.content == "second"]
        assert [entry.kind for entry in second_entries] == ["user"]
        assert not [entry for entry in app.conversation_entries if entry.content == "third"]


@pytest.mark.asyncio
async def test_tasks_command_shows_task_list_locally_in_both_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`/tasks` renders the shared list without involving the model.

    It is a TUI command, so it must never reach the agent: the regression it
    replaces was an unrecognized `/tasks` being sent as a user message, which the
    model answered with a failed get_task_list call.
    """
    pytest.importorskip("textual")

    from kolega_code.cli.app import KolegaCodeApp
    from kolega_code.cli.tui.widgets import ChatComposer

    class FakePlanningAgent(FakeCoderAgent):
        pass

    install_fake_agents(monkeypatch, planning_cls=FakePlanningAgent)

    project = tmp_path / "project"
    project.mkdir()
    config = build_test_config(project)
    store = SessionStore(tmp_path / "state")
    session = store.create(project, "code", config_summary(config))
    app = KolegaCodeApp(project_path=project, config=config, mode="code", store=store, session=session)

    def last_system_entry() -> str:
        return next(entry.content for entry in reversed(app.conversation_entries) if entry.kind == "system")

    async with app.run_test() as pilot:
        composer = app.query_one("#composer", ChatComposer)

        # Empty state, before anything has written a list.
        composer.load_text("/tasks")
        await app.on_chat_composer_submitted(ChatComposer.Submitted(composer, composer.text))
        assert messages.TASK_LIST_EMPTY_MESSAGE in last_system_entry()
        assert messages.TASK_LIST_HEADER in last_system_entry()
        # Purely local: no turn started and the agent never saw the text.
        assert app.agent_worker is None
        assert getattr(app.agent, "messages") == []
        assert composer.text == ""

        # Build mode owns the list; write one through the real tool extension.
        assert isinstance(app.agent, FakeCoderAgent)
        task_list_tools = extension_by_name(app.agent.kwargs["tool_extensions"], "cli-shared-task-list").tools
        await task_list_tools["update_task_list"]("- [x] inspect\n- [ ] ship")

        composer.load_text("/tasks")
        await app.on_chat_composer_submitted(ChatComposer.Submitted(composer, composer.text))
        assert "- [x] inspect\n- [ ] ship" in last_system_entry()
        assert app.agent_worker is None

        # The same command works in plan mode, where the list is read-only.
        await pilot.press("shift+tab")
        assert app.interaction_mode == "plan"

        composer.load_text("/tasks")
        await app.on_chat_composer_submitted(ChatComposer.Submitted(composer, composer.text))
        assert "- [x] inspect\n- [ ] ship" in last_system_entry()
        assert app.agent_worker is None
        assert getattr(app.agent, "messages") == []
        # Reading the list never mutates it.
        assert app.session.task_list_markdown == "- [x] inspect\n- [ ] ship"


@pytest.mark.asyncio
async def test_tasks_command_rejects_arguments(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("textual")

    from kolega_code.cli.app import KolegaCodeApp
    from kolega_code.cli.tui.widgets import ChatComposer

    install_fake_agents(monkeypatch)

    project = tmp_path / "project"
    project.mkdir()
    config = build_test_config(project)
    store = SessionStore(tmp_path / "state")
    session = store.create(project, "code", config_summary(config))
    app = KolegaCodeApp(project_path=project, config=config, mode="code", store=store, session=session)

    async with app.run_test():
        composer = app.query_one("#composer", ChatComposer)
        composer.load_text("/tasks add something")
        await app.on_chat_composer_submitted(ChatComposer.Submitted(composer, composer.text))

        content = next(entry.content for entry in reversed(app.conversation_entries) if entry.kind == "system")
        assert content == "Usage: /tasks"
        assert app.agent_worker is None
        assert getattr(app.agent, "messages") == []


async def _submit_via_enter(pilot, app, composer, text: str) -> None:
    """Submit through a real Enter press (so ChatComposer records history) and settle the turn.

    Awaiting the turn worker plus a short pause avoids the queued-message-drain
    teardown race (a 10ms timer fires after turn completion).
    """
    composer.focus()
    composer.load_text(text)
    await pilot.press("enter")
    worker = app.agent_worker
    if worker is not None:
        await worker.wait()
    await pilot.pause(0.05)


@pytest.mark.asyncio
async def test_textual_app_composer_up_arrow_recalls_last_submitted_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("textual")

    from kolega_code.cli.tui.widgets import ChatComposer

    app = _build_mention_test_app(tmp_path, monkeypatch)

    async with app.run_test() as pilot:
        composer = app.query_one("#composer", ChatComposer)
        composer.focus()

        await _submit_via_enter(pilot, app, composer, "first prompt")
        assert composer.text == ""

        await pilot.press("up")

        assert composer.text == "first prompt"
        assert composer.cursor_location == composer.document.end


@pytest.mark.asyncio
async def test_textual_app_composer_up_down_arrows_walk_prompt_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("textual")

    from kolega_code.cli.tui.widgets import ChatComposer

    app = _build_mention_test_app(tmp_path, monkeypatch)

    async with app.run_test() as pilot:
        composer = app.query_one("#composer", ChatComposer)
        composer.focus()

        for text in ("one", "two", "three"):
            await _submit_via_enter(pilot, app, composer, text)

        await pilot.press("up")
        assert composer.text == "three"
        await pilot.press("up")
        assert composer.text == "two"
        await pilot.press("up")
        assert composer.text == "one"
        # Clamped at the oldest entry.
        await pilot.press("up")
        assert composer.text == "one"

        await pilot.press("down")
        assert composer.text == "two"
        await pilot.press("down")
        assert composer.text == "three"


@pytest.mark.asyncio
async def test_textual_app_composer_down_past_newest_restores_draft(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("textual")

    from kolega_code.cli.tui.widgets import ChatComposer

    app = _build_mention_test_app(tmp_path, monkeypatch)

    async with app.run_test() as pilot:
        composer = app.query_one("#composer", ChatComposer)
        composer.focus()

        for text in ("one", "two"):
            await _submit_via_enter(pilot, app, composer, text)

        composer.load_text("my draft")
        composer.move_cursor(composer.document.end, record_width=False)

        await pilot.press("up")
        assert composer.text == "two"
        await pilot.press("up")
        assert composer.text == "one"

        await pilot.press("down")
        assert composer.text == "two"
        # Forward past the newest submitted prompt restores the draft.
        await pilot.press("down")
        assert composer.text == "my draft"
        # Navigation is over: Down falls back to normal cursor movement.
        await pilot.press("down")
        assert composer.text == "my draft"


@pytest.mark.asyncio
async def test_textual_app_composer_up_arrow_multiline_movement_not_hijacked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("textual")

    from kolega_code.cli.tui.widgets import ChatComposer

    app = _build_mention_test_app(tmp_path, monkeypatch)

    async with app.run_test() as pilot:
        composer = app.query_one("#composer", ChatComposer)
        composer.focus()

        await _submit_via_enter(pilot, app, composer, "one")

        composer.load_text("l1\nl2\nl3")
        composer.move_cursor(composer.document.end, record_width=False)

        # While the cursor can still move up within the draft, Up moves the cursor.
        await pilot.press("up")
        assert composer.text == "l1\nl2\nl3"
        assert composer.cursor_location[0] == 1
        await pilot.press("up")
        assert composer.text == "l1\nl2\nl3"
        assert composer.cursor_location[0] == 0

        # From the top line, Up recalls history instead.
        await pilot.press("up")
        assert composer.text == "one"


@pytest.mark.asyncio
async def test_textual_app_composer_up_arrow_soft_wrapped_line_moves_within_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("textual")

    from kolega_code.cli.tui.widgets import ChatComposer

    app = _build_mention_test_app(tmp_path, monkeypatch)

    async with app.run_test(size=(40, 30)) as pilot:
        composer = app.query_one("#composer", ChatComposer)
        composer.focus()

        await _submit_via_enter(pilot, app, composer, "one")

        long_line = "word " * 30
        composer.load_text(long_line)
        composer.move_cursor(composer.document.end, record_width=False)
        await pilot.pause()

        # The cursor is on a lower visual row of the soft-wrapped first line,
        # so Up moves within the line rather than recalling history.
        await pilot.press("up")

        assert composer.text == long_line
        assert composer.cursor_location[0] == 0
        assert 0 < composer.cursor_location[1] < len(long_line)
        assert composer._history_index is None


@pytest.mark.asyncio
async def test_textual_app_composer_history_skips_empty_and_consecutive_duplicates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("textual")

    from kolega_code.cli.tui.widgets import ChatComposer

    app = _build_mention_test_app(tmp_path, monkeypatch)

    async with app.run_test() as pilot:
        composer = app.query_one("#composer", ChatComposer)
        composer.focus()

        await _submit_via_enter(pilot, app, composer, "same")
        await _submit_via_enter(pilot, app, composer, "same")
        composer.load_text("")
        await pilot.press("enter")
        await pilot.pause()

        assert composer._prompt_history == ["same"]


@pytest.mark.asyncio
async def test_textual_app_composer_submit_resets_history_navigation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("textual")

    from kolega_code.cli.tui.widgets import ChatComposer

    app = _build_mention_test_app(tmp_path, monkeypatch)

    async with app.run_test() as pilot:
        composer = app.query_one("#composer", ChatComposer)
        composer.focus()

        await _submit_via_enter(pilot, app, composer, "one")

        # Recall and edit the prompt, then submit the edited version.
        await pilot.press("up")
        assert composer.text == "one"
        await pilot.press("x")
        assert composer.text == "onex"
        await pilot.press("enter")
        worker = app.agent_worker
        if worker is not None:
            await worker.wait()
        await pilot.pause(0.05)

        assert composer._prompt_history == ["one", "onex"]
        # Fresh navigation recalls the newest entry, not a stale index.
        await pilot.press("up")
        assert composer.text == "onex"


@pytest.mark.asyncio
async def test_textual_app_composer_up_arrow_prefers_question_options_over_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("textual")

    from kolega_code.cli.tui.state import PendingQuestion
    from kolega_code.cli.tui.widgets import ActionList, ChatComposer

    app = _build_mention_test_app(tmp_path, monkeypatch)

    async with app.run_test() as pilot:
        composer = app.query_one("#composer", ChatComposer)
        await _submit_via_enter(pilot, app, composer, "earlier prompt")

        # An ask_user_choice question is pending: its option list wins over history recall.
        app._pending_question = PendingQuestion(question="Choose?", options=["A", "B"], request_id="req-test")
        app._show_question_options("Choose?", ["A", "B"])
        app._set_chat_enabled(True)
        composer.focus()
        composer.load_text("custom answer draft")
        composer.move_cursor((0, 0), record_width=False)
        await pilot.pause()

        await pilot.press("up")

        question_actions = app.query_one("#question_actions", ActionList)
        assert app.focused is question_actions
        assert composer.text == "custom answer draft"

        app._pending_question = None
        app._set_question_actions_visible(False)


@pytest.mark.asyncio
async def test_textual_app_composer_prompt_history_persists_across_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("textual")

    from kolega_code.cli.app import KolegaCodeApp
    from kolega_code.cli.prompt_history import load_prompt_history, prompt_history_path
    from kolega_code.cli.tui.widgets import ChatComposer

    install_fake_agents(monkeypatch)

    project = tmp_path / "project"
    project.mkdir()
    config = build_test_config(project)
    store = SessionStore(tmp_path / "state")
    session = store.create(project, "code", config_summary(config))

    async def run_submitting_app(app_session) -> None:
        app = KolegaCodeApp(project_path=project, config=config, mode="code", store=store, session=app_session)
        async with app.run_test() as pilot:
            composer = app.query_one("#composer", ChatComposer)
            await _submit_via_enter(pilot, app, composer, "persisted prompt")
            # A consecutive duplicate is not persisted twice.
            await _submit_via_enter(pilot, app, composer, "persisted prompt")

    await run_submitting_app(session)

    assert prompt_history_path(store.root).exists()
    assert load_prompt_history(store.root) == ["persisted prompt"]

    # A later run in the same project recalls the persisted prompt.
    second_session = store.create(project, "code", config_summary(config))
    app = KolegaCodeApp(project_path=project, config=config, mode="code", store=store, session=second_session)
    async with app.run_test() as pilot:
        composer = app.query_one("#composer", ChatComposer)
        composer.focus()

        await pilot.press("up")

        assert composer.text == "persisted prompt"


@pytest.mark.asyncio
async def test_textual_app_composer_prompt_history_restored_on_mount_orders_newest_last(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("textual")

    from kolega_code.cli.app import KolegaCodeApp
    from kolega_code.cli.prompt_history import save_prompt_history
    from kolega_code.cli.tui.widgets import ChatComposer

    install_fake_agents(monkeypatch)

    project = tmp_path / "project"
    project.mkdir()
    config = build_test_config(project)
    store = SessionStore(tmp_path / "state")
    session = store.create(project, "code", config_summary(config))
    save_prompt_history(store.root, ["older", "newer"])

    app = KolegaCodeApp(project_path=project, config=config, mode="code", store=store, session=session)

    async with app.run_test() as pilot:
        composer = app.query_one("#composer", ChatComposer)
        composer.focus()
        assert composer.prompt_history == ["older", "newer"]

        await pilot.press("up")
        assert composer.text == "newer"
        await pilot.press("up")
        assert composer.text == "older"
