"""Git metadata for reproducibility: commit hash and dirty-tree detection.

Inside Docker the repository is bind-mounted, so ``git`` works directly. The ``GIT_COMMIT``
environment variable takes precedence so images without a ``.git`` folder still log a hash.
"""

from __future__ import annotations

import os
import subprocess

from pipelines.common.logging_utils import get_logger

logger = get_logger(__name__)

# Files rewritten by the pipeline itself; changes to them do not break commit-based reproducibility.
IGNORED_DIRTY_FILES = frozenset({"dvc.lock"})
IGNORED_DIRTY_PREFIXES = ("data/", "models/", "reports/", "logs/")


class DirtyTreeError(RuntimeError):
    """Raised when training is attempted on uncommitted source changes."""


def _git(*args: str) -> str:
    """Run a git command in the current directory and return stdout without trailing newlines.

    Leading whitespace is kept: in ``git status --porcelain`` output a leading space is the
    index status column, and stripping it shifts the path by one character.
    """
    result = subprocess.run(
        ["git", *args], capture_output=True, text=True, check=True, timeout=30
    )
    return result.stdout.rstrip("\n")


def git_commit() -> str:
    """Return the current commit hash, or ``"unknown"`` when it cannot be determined."""
    env_commit = os.environ.get("GIT_COMMIT", "").strip()
    if env_commit:
        return env_commit
    try:
        return _git("rev-parse", "HEAD")
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("Could not read git commit: %s", exc)
        return "unknown"


def parse_dirty_files(porcelain: str) -> list[str]:
    """Extract changed paths from ``git status --porcelain`` output, ignoring pipeline outputs."""
    changed: list[str] = []
    for line in porcelain.splitlines():
        if len(line) < 4:
            continue
        path = line[3:]
        if " -> " in path:  # renames: "old -> new"
            path = path.split(" -> ", 1)[1]
        path = path.strip().strip('"')
        if path in IGNORED_DIRTY_FILES or path.startswith(IGNORED_DIRTY_PREFIXES):
            continue
        changed.append(path)
    return changed


def dirty_files() -> list[str] | None:
    """Return tracked files with uncommitted changes, or ``None`` if git is unavailable."""
    try:
        return parse_dirty_files(_git("status", "--porcelain", "--untracked-files=no"))
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("Could not read git status: %s", exc)
        return None


def ensure_clean_tree(stage: str) -> bool:
    """Refuse to continue on a dirty working tree unless ``ALLOW_DIRTY=1``.

    Returns:
        ``True`` when the tree is dirty but explicitly allowed (the caller tags the run),
        ``False`` when the tree is clean or git is unavailable.

    Raises:
        DirtyTreeError: if the tree is dirty and ``ALLOW_DIRTY`` is not ``1``.
    """
    changed = dirty_files()
    if not changed:
        return False
    listing = ", ".join(changed[:10]) + (" ..." if len(changed) > 10 else "")
    if os.environ.get("ALLOW_DIRTY", "0") == "1":
        logger.warning(
            "!!! %s runs on a DIRTY tree (%s). Results are NOT reproducible from a commit. !!!",
            stage,
            listing,
        )
        return True
    raise DirtyTreeError(
        f"{stage} refused: uncommitted changes in {listing}. Commit first or set ALLOW_DIRTY=1."
    )
