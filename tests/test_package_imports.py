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


#: The package root re-exports the agent stack, but resolving those names is
#: deferred to first access. Importing the package or the CLI entrypoint must not
#: build the base agent, its concrete subclasses or the session composition tree.
_AGENT_STACK_CHECK = """
import sys
import kolega_code
import kolega_code.cli.main as cli_main

heavy = [
    name
    for name in (
        "kolega_code.agent.baseagent",
        "kolega_code.agent.coder",
        "kolega_code.agent.custom_agents",
        "kolega_code.agent.tools",
        "kolega_code.agent.prompt_dump",
        "kolega_code.cli.updater",
        "kolega_code.session.composition",
    )
    if name in sys.modules
]
assert not heavy, f"import kolega_code.cli.main eagerly loaded: {heavy}"

assert cli_main.CoderAgent.__name__ == "CoderAgent"
assert "kolega_code.agent.baseagent" in sys.modules
assert "kolega_code.agent.tools" in sys.modules
assert cli_main.current_version() == kolega_code.__version__
assert "kolega_code.cli.updater" in sys.modules
"""

#: Lazy re-exports stay part of the supported public API: direct imports,
#: attribute access, ``__all__`` and ``dir()`` all resolve the real objects.
_LAZY_PACKAGE_EXPORTS_CHECK = """
import sys
import kolega_code

assert "kolega_code.agent.baseagent" not in sys.modules
assert "CoderAgent" in dir(kolega_code)
assert "CoderAgent" in kolega_code.__all__
assert "ToolExtension" in kolega_code.__all__

from kolega_code import AgentConfig, CoderAgent, Message, skill_extensions
from kolega_code.agent import BaseAgent, PromptExtension, ToolExtension

assert CoderAgent is sys.modules["kolega_code.agent.coder"].CoderAgent
assert BaseAgent is sys.modules["kolega_code.agent.baseagent"].BaseAgent
assert AgentConfig is kolega_code.config.AgentConfig
assert Message is sys.modules["kolega_code.llm.models"].Message
assert ToolExtension is kolega_code.agent.ToolExtension
assert PromptExtension.__name__ == "PromptExtension"
assert skill_extensions.__name__ == "skill_extensions"

from kolega_code.services import lsp as lsp_package
assert "kolega_code.services.lsp.manager" not in sys.modules
assert lsp_package.LspConfig is sys.modules["kolega_code.services.lsp.config"].LspConfig
assert lsp_package.LspManager.__name__ == "LspManager"

from kolega_code.browser_extension import FramingError
assert FramingError is sys.modules["kolega_code.browser_extension.framing"].FramingError

from kolega_code.mcp import MCPService
assert MCPService is sys.modules["kolega_code.mcp.service"].MCPService

try:
    kolega_code.MissingPublicName
except AttributeError as exc:
    assert "MissingPublicName" in str(exc)
else:
    raise AssertionError("unknown attribute must raise AttributeError")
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


def test_cli_start_does_not_load_the_agent_stack() -> None:
    """The package root exports the agent stack lazily, so a CLI start that only
    parses arguments or lists sessions does not build the base agent.

    The entrypoint still resolves ``CoderAgent`` for ``ask``, including callers
    that patch it on the module before invoking ``main``.
    """
    result = subprocess.run(
        [sys.executable, "-c", _AGENT_STACK_CHECK],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr


def test_lazy_package_exports_resolve_the_public_api() -> None:
    """Every supported root re-export still resolves to the same object."""
    result = subprocess.run(
        [sys.executable, "-c", _LAZY_PACKAGE_EXPORTS_CHECK],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
