"""Guard the package's import-time footprint.

``import kolega_code`` must never load the optional native Tinker stack:
``providers/tinker.py`` imports tinker-cookbook (and therefore torch) at module
load whenever the ``[tinker]`` extra is installed, torch takes ~0.6s to import,
and torch.package monkey-patches ``inspect.getfile`` process-wide — which taxes
every Textual widget mount in the TUI. Providers are loaded lazily per session;
only the dependency-free ``tinker_trace`` leaf module is exported eagerly.

Run in a subprocess so the check is independent of what this test process has
already imported. In environments without the ``[tinker]`` extra the assertion
is trivially true; with it installed (the dev venv), this catches any eager
import creeping back into the package root.

The same guard covers the web-fetch HTML extraction stack and the Firecrawl SDK,
which only a fetch or a keyed search needs but which used to load on every CLI
start.
"""

import subprocess
import sys

_CHECK = """
import sys
import kolega_code

heavy = [name for name in ("torch", "tinker", "tinker_cookbook") if name in sys.modules]
assert not heavy, f"import kolega_code eagerly loaded: {heavy}"
assert kolega_code.TokenTraceRecord is not None
assert kolega_code.TinkerTraceRecord is not None
assert issubclass(kolega_code.TinkerTraceRecord, kolega_code.TokenTraceRecord)
"""

#: The HTML extraction stack (trafilatura plus its htmldate/dateparser/courlan
#: tree, readability, markdownify) costs ~215 ms of import work. It is only
#: needed once a fetch extracts HTML, so it must not load on a CLI start.
_WEB_FETCH_CHECK = """
import sys
import kolega_code.cli.main

heavy = [name for name in ("trafilatura", "readability", "markdownify") if name in sys.modules]
assert not heavy, f"import kolega_code.cli.main eagerly loaded: {heavy}"
"""

#: bs4 pulls in soupsieve, chardet and lxml's builder (~55 ms). Only decoding a
#: fetched body or extracting HTML needs it, so it may not load on a CLI start.
_BS4_CHECK = """
import sys
import kolega_code.cli.main
from kolega_code.agent.tool_backend.web_fetch import extractors, pipeline

heavy = [name for name in ("bs4", "lxml") if name in sys.modules]
assert not heavy, f"import kolega_code.cli.main eagerly loaded: {heavy}"
assert extractors.DEFAULT_EXTRACTOR and pipeline.WebContent
"""

#: aiohttp backs the messaging gateway's Telegram adapter (~110 ms of import
#: work). The LLM error mapper only needs it to classify an exception that must
#: already have imported it, so it may not load on a CLI start.
_AIOHTTP_CHECK = """
import sys
import kolega_code.cli.main
import kolega_code.llm.exceptions

assert "aiohttp" not in sys.modules, "import kolega_code.cli.main eagerly loaded: aiohttp"
"""

#: The aiogram SDK (~3.5 s and ~150 MB) is only needed to instantiate the
#: Telegram adapter. Formatting, token validation and the gateway modules that
#: share the formatter must not load it; accessing TelegramAdapter still may.
_AIOGRAM_CHECK = """
import sys
import kolega_code.gateway.adapters.telegram.formatting
from kolega_code.gateway.adapters.telegram import chunk_text, telegram_html
from kolega_code.gateway.adapters.telegram.validation import validate_bot_token
import kolega_code.gateway.bridge
import kolega_code.gateway.sessions
import kolega_code.gateway.control_relay
import tempfile
from kolega_code.cli.gateway import run_gateway
from kolega_code.cli.main import parse_args

assert "aiogram" not in sys.modules, "telegram helpers eagerly loaded aiogram"
assert validate_bot_token("123456:fake-bot-token-for-tests-only") == "123456:fake-bot-token-for-tests-only"
assert chunk_text and telegram_html

with tempfile.TemporaryDirectory() as state_dir:
    args = parse_args(
        ["gateway", "telegram", "setup", "--token", "123456:fake-bot-token-for-tests-only", "--state-dir", state_dir]
    )
    assert run_gateway(args) == 0
assert "aiogram" not in sys.modules, "gateway telegram setup eagerly loaded aiogram"

from kolega_code.gateway.adapters.telegram import TelegramAdapter

assert TelegramAdapter.__name__ == "TelegramAdapter"
assert "aiogram" in sys.modules
"""

#: httpx costs ~50 ms of client/SSL/h11 setup. The LLM error mapper classifies an
#: httpx exception from ``sys.modules`` (it can only exist once a client imported
#: httpx), and the OAuth refresh, catalog refresh and MCP transport paths import it
#: when they make a request. None of them needs it on a CLI start.
_HTTPX_CHECK = """
import sys
import kolega_code.cli.main

assert "httpx" not in sys.modules, "import kolega_code.cli.main eagerly loaded: httpx"
"""

#: firecrawl-py builds its entire pydantic type tree at import time (~205 ms).
#: Only a keyed Firecrawl search uses the SDK, so it may not load on a CLI start.
_FIRECRAWL_CHECK = """
import sys
import kolega_code.cli.main
import kolega_code.agent.tool_backend.search_backends.firecrawl

assert "firecrawl" not in sys.modules, "import kolega_code.cli.main eagerly loaded: firecrawl"
"""

#: difflib is only needed to render an edit preview or to suggest a spelling when
#: skill activation fails. It used to load through the edit-preview helper and the
#: skill catalog on every CLI start.
_DIFFLIB_CHECK = """
import sys
import kolega_code.cli.main
from kolega_code.cli import skills
from kolega_code.agent.tool_backend import edit_preview

assert "difflib" not in sys.modules, "import kolega_code.cli.main eagerly loaded: difflib"
assert edit_preview.build_diff_preview("before\\n", "after\\n", "demo.txt") is not None
assert skills.close_skill_matches("wgt", []) == []
assert "difflib" in sys.modules, "edit previews and skill suggestions must still import difflib"
"""

#: Tool backends build their dispatchers and services (session usage, snapshots,
#: LSP edits, eval kernels) on construction. A CLI invocation that never builds
#: an agent -- ``--help``, ``--version``, ``sessions ...`` -- should not pay for
#: that import tree.
_TOOL_BACKEND_CHECK = """
import sys
import kolega_code.cli.main

heavy = [
    name
    for name in (
        "kolega_code.agent.tool_backend.agent_tool",
        "kolega_code.agent.tool_backend.edit_tool",
        "kolega_code.agent.tool_backend.snapshot_tool",
        "kolega_code.services.snapshots",
    )
    if name in sys.modules
]
assert not heavy, f"import kolega_code.cli.main eagerly loaded: {heavy}"

from kolega_code.agent.tool_backend.edit_tool import EditTool
from kolega_code.agent.tool_backend.snapshot_tool import SnapshotTool

assert EditTool is not None and SnapshotTool is not None
"""


#: Pillow, PyYAML and pathspec parse files only when a session shows an image,
#: discovers a skill/custom agent or builds a gitignore matcher. Importing them
#: costs ~18-22 ms each (pathspec probes optional backends, Pillow loads codec
#: tables), so the three trees were ~60 ms of every CLI start, including
#: ``--help`` and one-shot commands.
_FILE_PARSER_CHECK = """
import sys
import kolega_code.cli.main
from kolega_code.cli import file_index, skills
from kolega_code.services import workspace_scan
from kolega_code.utils import images

heavy = [name for name in ("PIL", "yaml", "pathspec") if name in sys.modules]
assert not heavy, f"import kolega_code.cli.main eagerly loaded: {heavy}"
assert images.resize_base64_image_to_limit is not None
assert file_index.WorkspaceFileIndex and skills.discover_skills and workspace_scan.scan_workspace
"""


def test_importing_the_package_does_not_load_the_native_tinker_stack() -> None:
    result = subprocess.run(
        [sys.executable, "-c", _CHECK],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr


def test_cli_start_does_not_load_file_parser_backends() -> None:
    """Pillow, PyYAML and pathspec load on first use, not on start.

    Their module trees cost ~60 ms of import work and every CLI invocation paid
    it even when it never rendered an image, loaded a skill or scanned a
    workspace. The module-level helpers stay importable, so the lazy import
    lives inside the function that parses the file.
    """
    result = subprocess.run(
        [sys.executable, "-c", _FILE_PARSER_CHECK],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr


def test_cli_start_does_not_load_the_html_extraction_stack() -> None:
    """trafilatura/readability/markdownify load on first extraction, not on start.

    They cost ~215 ms of import work; ``web_fetch`` is the only caller and most
    sessions never fetch a page.
    """
    result = subprocess.run(
        [sys.executable, "-c", _WEB_FETCH_CHECK],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr


def test_cli_start_does_not_load_bs4() -> None:
    """bs4/lxml load on the first fetched body or extracted page, not on start.

    Importing them costs ~55 ms of parser and encoding-detector setup; every
    CLI invocation paid it even when the session never fetched a page.
    """
    result = subprocess.run(
        [sys.executable, "-c", _BS4_CHECK],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr


def test_cli_start_does_not_load_aiohttp() -> None:
    """aiohttp loads on the gateway's first Telegram call, not on start.

    Importing it costs ~110 ms of aiohttp client/connector construction; the LLM
    error mapper is the only startup-path importer and classifies aiohttp errors
    from ``sys.modules`` instead.
    """
    result = subprocess.run(
        [sys.executable, "-c", _AIOHTTP_CHECK],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr


def test_telegram_helpers_do_not_load_aiogram() -> None:
    """aiogram loads only when the Telegram adapter class is used.

    Importing it costs ~3.5 s and ~150 MB. Formatting, token validation, the
    TUI settings save path, the gateway CLI and the shared gateway modules that
    import the formatter do not need the SDK.
    """
    result = subprocess.run(
        [sys.executable, "-c", _AIOGRAM_CHECK],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr


def test_cli_start_does_not_load_httpx() -> None:
    """httpx loads on the first request that needs a client, not on start.

    Importing it costs ~50 ms of client/SSL/h11 setup, and it used to arrive
    through ``llm.exceptions``, ``auth.tokens``, ``llm.timeouts``, the model
    catalogs or the MCP transport. The error mapper resolves httpx exception
    classes from ``sys.modules``; the rest import it inside the call that makes
    a request. Deferring them cut CLI-start import time by ~37 ms.
    """
    result = subprocess.run(
        [sys.executable, "-c", _HTTPX_CHECK],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr


def test_cli_start_does_not_load_the_firecrawl_sdk() -> None:
    """The Firecrawl SDK loads on the first keyed search, not on start.

    Importing it costs ~205 ms of pydantic type construction; the keyless path
    talks to the REST endpoint over httpx and most sessions never select the
    backend at all.
    """
    result = subprocess.run(
        [sys.executable, "-c", _FIRECRAWL_CHECK],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr


def test_cli_start_does_not_load_difflib() -> None:
    """difflib loads for a diff or a skill suggestion, not on start.

    The edit-preview helper and the skill catalog imported it at module scope,
    so every CLI start carried its parser tables even when the session never
    rendered an edit or misspelled a skill.
    """
    result = subprocess.run(
        [sys.executable, "-c", _DIFFLIB_CHECK],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr


def test_cli_start_does_not_load_tool_backends() -> None:
    """Tool backends load when an agent builds its collection, not on start.

    Their imports pull in session usage and journals, snapshots, LSP edits and
    the eval stack; ``--help``, ``--version`` and session listing never construct
    a collection.
    """
    result = subprocess.run(
        [sys.executable, "-c", _TOOL_BACKEND_CHECK],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
