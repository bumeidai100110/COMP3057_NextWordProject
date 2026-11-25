"""Provenance snapshot attached to every diagnostic JSON output.

The collector never prints noise and never raises on a missing toolchain:
git failures degrade to ``"unknown"`` plus a ``git_available: False`` flag, and
a missing torch installation degrades to ``"not-installed"``.
"""

from __future__ import annotations

import platform
import subprocess
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_GIT_TIMEOUT_SECONDS = 10


def _git_output(args: list[str]) -> tuple[str, bool]:
    """Run a read-only git invocation.

    Args:
        args: Git sub-command arguments, e.g. ``["rev-parse", "--short", "HEAD"]``.

    Returns:
        Tuple of ``(stdout.strip(), git_available)``. The availability flag is
        ``False`` when git is missing, the command times out, or it exits non-zero.
    """
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=_REPO_ROOT,
            check=False,
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "", False
    if result.returncode != 0:
        return "", False
    return result.stdout.strip(), True


def _torch_version() -> str:
    """Return torch version string, or ``"not-installed"`` without raising."""
    try:
        import torch
    except ImportError:
        return "not-installed"
    return torch.__version__


def _default_device() -> str:
    """Resolve a default device label when the caller did not pass one."""
    try:
        import torch
    except ImportError:
        return "unknown"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def collect_provenance(seed: int | None = None, device: str | None = None) -> dict:
    """Collect a small environment snapshot for reproducibility records.

    Args:
        seed: Seed used for the measurement, if any; recorded verbatim.
        device: Device label recorded verbatim. Resolved from torch when ``None``.

    Returns:
        Dictionary containing ``git_commit``, ``git_dirty``, ``python_version``,
        ``torch_version``, ``device`` and ``seed``. If git cannot be invoked,
        ``git_commit`` is ``"unknown"`` and an extra ``git_available: False``
        flag is attached to the same dictionary.
    """
    commit, git_ok = _git_output(["rev-parse", "--short", "HEAD"])
    status, status_ok = _git_output(["status", "--porcelain"])

    provenance: dict = {
        "git_commit": commit if git_ok and commit else "unknown",
        "git_dirty": bool(status) if status_ok else False,
        "python_version": platform.python_version(),
        "torch_version": _torch_version(),
        "device": device if device is not None else _default_device(),
        "seed": seed,
    }
    if not git_ok:
        provenance["git_available"] = False
    return provenance
