"""Stable project identity derivation."""

from __future__ import annotations

import hashlib
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from subprocess import run as run_subprocess

from kolega_code.git_env import git_env


@dataclass(frozen=True, slots=True)
class ProjectIdentity:
    kind: str
    identity: str
    display_path: str

    @property
    def directory_key(self) -> str:
        digest = hashlib.sha256(f"project-memory-v1\0{self.identity}".encode()).hexdigest()[:24]
        identity_path = Path(self.identity.partition(":")[2])
        if self.kind == "git-common-dir" and identity_path.name == ".git":
            identity_path = identity_path.parent
        name = identity_path.name or "project"
        slug = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip(".-")[:40] or "project"
        return f"{slug}-{digest}"


def resolve_project_identity(project_path: Path | str) -> ProjectIdentity:
    project = Path(project_path).expanduser().resolve()
    common_dir = resolve_git_common_dir(project)
    if common_dir is not None:
        canonical = common_dir.resolve()
        return ProjectIdentity("git-common-dir", f"git:{canonical}", str(project))
    return ProjectIdentity("path", f"path:{project}", str(project))


def _has_git_metadata(directory: Path) -> bool:
    """Whether Git could discover a repository from ``directory``.

    ``_run_rev_parse`` runs with ``git_env()``, which removes ``GIT_DIR`` and the
    other variables that retarget discovery, so a repository is reachable only
    through a ``.git`` entry (directory or worktree file) in the path's ancestry
    or a bare repository at ``directory`` or above it.
    """
    candidate = directory
    try:
        if not candidate.exists():
            # Let Git report the missing path exactly as it does today.
            return True
        if candidate.is_file():
            candidate = candidate.parent
        for parent in (candidate, *candidate.parents):
            if (parent / ".git").exists():
                return True
            if (parent / "HEAD").is_file() and (parent / "objects").is_dir() and (parent / "refs").is_dir():
                return True
        return False
    except OSError:
        return True


def _run_rev_parse(directory: Path, flag: str) -> str | None:
    if not _has_git_metadata(directory):
        return None
    try:
        result = run_subprocess(
            ["git", "-C", str(directory), "rev-parse", flag],
            check=False,
            capture_output=True,
            text=True,
            timeout=3,
            env=git_env(),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode:
        return None
    value = result.stdout.removesuffix("\n").removesuffix("\r")
    if not value.strip() or "\n" in value or "\r" in value:
        return None
    return value


def _resolve_rev_parse_path(directory: Path, value: str) -> Path:
    resolved = Path(value)
    if not resolved.is_absolute():
        resolved = directory / resolved
    return resolved.resolve(strict=False)


def resolve_git_worktree_root(path: Path | str) -> Path | None:
    """Return the containing Git worktree root for an existing path or ancestor."""
    candidate = Path(path).expanduser().resolve(strict=False)
    while not candidate.exists() and candidate.parent != candidate:
        candidate = candidate.parent
    if candidate.is_file():
        candidate = candidate.parent
    value = _run_rev_parse(candidate, "--show-toplevel")
    if value is None or value == "--show-toplevel":
        return None
    return _resolve_rev_parse_path(candidate, value)


def resolve_git_common_dir(path: Path | str) -> Path | None:
    """Return the containing repository's shared Git directory, if any.

    Linked worktrees resolve to the same common directory as their primary
    checkout. The returned path is absolute but is not required to exist.
    """
    project = Path(path).expanduser().resolve()
    value = _run_rev_parse(project, "--git-common-dir")
    if value == "--git-common-dir":
        # Older Git echoes unknown rev-parse flags verbatim with exit code 0.
        value = _run_rev_parse(project, "--git-dir")
        if value == "--git-dir":
            return None
    if value is None:
        return None
    return _resolve_rev_parse_path(project, value)
