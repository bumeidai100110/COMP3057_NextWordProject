"""Path guard for smoke / trial runs.

Any one-off forward/backward probe or CLI smoke run must write under the
system temporary directory and never inside the repository ``runs/`` subtree.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from nwlm.config import PROJECT_ROOT

RUNS_DIR = (PROJECT_ROOT / "runs").resolve()


def assert_smoke_dir_outside_runs(path: str | Path) -> Path:
    """Resolve ``path`` and require it to be a temp-dir path outside ``runs/``.

    Returns the resolved path. Raises ``AssertionError`` when the path sits
    under the repository ``runs/`` subtree or outside the system temp dir.
    """
    resolved = Path(path).resolve()
    if resolved == RUNS_DIR or RUNS_DIR in resolved.parents:
        raise AssertionError(f"smoke path must not live under runs/: {resolved}")
    tmp_root = Path(tempfile.gettempdir()).resolve()
    if resolved != tmp_root and tmp_root not in resolved.parents:
        raise AssertionError(f"smoke path must live under the system temp dir: {resolved}")
    return resolved
