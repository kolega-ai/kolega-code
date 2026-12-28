"""Unit tests for LSP registry loading, extension lookup, server resolution, and user config merging."""

from pathlib import Path
from typing import Any

from kolega_code.services.lsp import LspConfig, LspRegistry


# ---------------------------------------------------------------------------
# registry loading
# ---------------------------------------------------------------------------


def test_registry_loads_presets():
    """Bundled presets are loaded and indexed."""
    registry = LspRegistry()
    langs = registry.languages
    assert len(langs) >= 20
    assert "python" in langs
    assert "javascript" in langs
    assert "typescript" in langs
    assert "rust" in langs


def test_registry_extension_lookup():
    """Extensions resolve to correct language IDs."""
    registry = LspRegistry()
    assert registry.language_for_extension(".py") == "python"
    assert registry.language_for_extension(".PY") == "python"  # case-insensitive
    assert registry.language_for_extension(".rs") == "rust"
    assert registry.language_for_extension(".ts") == "typescript"
    assert registry.language_for_extension(".tsx") == "typescript"
    assert registry.language_for_extension(".go") == "go"


def test_registry_filename_lookup():
    """Exact filenames resolve correctly."""
    registry = LspRegistry()
    assert registry.language_for_filename("Dockerfile") == "docker"


def test_registry_unknown_extension_returns_none():
    """Unknown extensions return None."""
    registry = LspRegistry()
    assert registry.language_for_extension(".xyzzy") is None


# ---------------------------------------------------------------------------
# server resolution
# ---------------------------------------------------------------------------


def test_resolve_server_finds_available_binary():
    """Python language server resolves when pyright is on PATH."""
    registry = LspRegistry()
    bin_path, spec, candidates = registry.resolve_server("python")
    # pyright may or may not be installed; the function should not crash
    assert isinstance(candidates, list)
    assert len(candidates) > 0
    # If pyright is installed, it should be found
    if bin_path:
        assert spec is not None
        assert "pyright" in spec.name or "basedpyright" in spec.name
        assert "pyright-langserver" in bin_path or "basedpyright" in bin_path


def test_resolve_server_unknown_language():
    """Unknown language returns empty results."""
    registry = LspRegistry()
    bin_path, spec, candidates = registry.resolve_server("nonexistent")
    assert bin_path is None
    assert spec is None
    assert candidates == []


# ---------------------------------------------------------------------------
# user config merging
# ---------------------------------------------------------------------------


def test_user_preferences_reorder_servers():
    """User preference moves preferred server to front of candidates list."""
    config = LspConfig(
        preferences={"python": "basedpyright"},
    )
    registry = LspRegistry(config=config)
    _, _, candidates = registry.resolve_server("python")
    # basedpyright should be first
    assert candidates[0].name == "basedpyright"


def test_user_config_disabled_language():
    """Disabled language is pruned from the registry."""
    config = LspConfig(disabled_languages=["python"])
    registry = LspRegistry(config=config)
    assert "python" not in registry.languages
    assert registry.language_for_extension(".py") is None


def test_auto_fallback_false_only_checks_preferred_server(monkeypatch):
    """When fallback is disabled, an available alternative is not selected."""
    config = LspConfig(
        custom_servers={
            "missing": {"bin": "missing-bin", "languages": ["python"]},
            "available": {"bin": "available-bin", "languages": ["python"]},
        },
        preferences={"python": "missing"},
    )
    registry = LspRegistry(config=config)

    monkeypatch.setattr(
        "kolega_code.services.lsp.registry.shutil.which",
        lambda binary: f"/bin/{binary}" if binary == "available-bin" else None,
    )

    bin_path, matched, _ = registry.resolve_server("python", auto_fallback=False)
    assert bin_path is None
    assert matched is None

    bin_path, matched, _ = registry.resolve_server("python", auto_fallback=True)
    assert bin_path == "/bin/available-bin"
    assert matched is not None
    assert matched.name == "available"


def test_lsp_config_defaults():
    """LspConfig has sensible defaults."""
    cfg = LspConfig()
    assert cfg.enabled is True
    assert cfg.auto_diagnostics_on_edit is True
    assert cfg.auto_fallback is True
    assert cfg.prompt_on_missing is True
    assert cfg.max_diagnostics == 20
    assert cfg.disabled_languages == []
    assert cfg.preferences == {}
    assert cfg.custom_servers == {}


def test_bundled_presets_are_parsed_once_and_cloned_per_registry(monkeypatch):
    """Parsing the YAML registry is cached; each registry gets private copies."""
    from kolega_code.services.lsp import registry as registry_module

    registry_module._bundled_presets.cache_clear()
    reads: list[Path] = []
    original_read_text = Path.read_text

    def counting_read_text(path: Path, *args: Any, **kwargs: Any) -> str:
        if path == registry_module._PRESETS_PATH:
            reads.append(path)
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", counting_read_text)
    try:
        first = LspRegistry()
        second = LspRegistry()
        assert len(reads) == 1
        first_python = first.get("python")
        second_python = second.get("python")
        third_python = LspRegistry().get("python")
        assert first_python is not None and second_python is not None and third_python is not None

        first_python.extensions.append(".mutated")
        assert ".mutated" not in second_python.extensions
        assert ".mutated" not in third_python.extensions
    finally:
        registry_module._bundled_presets.cache_clear()
