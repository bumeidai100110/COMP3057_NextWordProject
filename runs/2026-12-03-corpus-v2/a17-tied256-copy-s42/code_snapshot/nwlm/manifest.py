"""Run manifest: reproducibility snapshot written at every training start.

The manifest records the git revision, per-source-file sha256, toolchain
versions, full command line, seed, the resolved configuration, per-module
parameter counts and the GPU model. A run whose output directory lacks a
``run_manifest.json`` must be marked ``UNTRACEABLE`` in any later report.

Nothing here raises on a missing optional toolchain: unavailable fields
degrade to ``"unknown"`` rather than aborting training.
"""

from __future__ import annotations

import hashlib
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

from .config import Config

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SOURCE_FILES = ("models.py", "training.py", "config.py", "train.py")
_SOURCE_DIR = _REPO_ROOT / "code"


def _sha256_file(path: Path) -> str:
    try:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(65536), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return "unknown"


def _git_revision() -> tuple[str, bool, bool]:
    """Return ``(HEAD, git_available, dirty)``.

    ``dirty`` is True when the working tree has uncommitted entries; an unknown
    revision (git unavailable) reports dirty=True so a snapshot can never look
    cleaner than its provenance.
    """
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=_REPO_ROOT,
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            status = subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=_REPO_ROOT,
                check=False,
                capture_output=True,
                text=True,
                timeout=10,
            )
            dirty = bool(status.stdout.strip()) if status.returncode == 0 else True
            return result.stdout.strip(), True, dirty
    except (OSError, subprocess.TimeoutExpired):
        pass
    return "unknown", False, True


def _dependency_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for module_name in ("numpy", "torch"):
        try:
            module = __import__(module_name)
            versions[module_name] = getattr(module, "__version__", "unknown")
        except ImportError:
            versions[module_name] = "not-installed"
    return versions


def _source_hashes() -> dict[str, str]:
    paths = {
        "models.py": _SOURCE_DIR / "nwlm" / "models.py",
        "training.py": _SOURCE_DIR / "nwlm" / "training.py",
        "config.py": _SOURCE_DIR / "nwlm" / "config.py",
        "train.py": _SOURCE_DIR / "train.py",
    }
    return {name: _sha256_file(path) for name, path in paths.items()}


def _toolchain() -> dict[str, str]:
    info: dict[str, str] = {
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_version"] = torch.version.cuda or "unknown"
        info["cudnn_version"] = str(torch.backends.cudnn.version())
        info["cudnn_deterministic"] = str(torch.backends.cudnn.deterministic)
        info["cudnn_benchmark"] = str(torch.backends.cudnn.benchmark)
        force_cpu = os.environ.get("NWLM_FORCE_CPU", "") == "1"
        info["cuda_available"] = str(torch.cuda.is_available())
        if torch.cuda.is_available() and torch.cuda.device_count() > 0 and not force_cpu:
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["gpu_total_memory_mib"] = str(round(props.total_memory / 1024**2, 1))
        else:
            info["gpu_name"] = "cpu"
    except ImportError:
        info["torch_version"] = "not-installed"
    return info


def collect_manifest(
    cfg: Config,
    model: Any,
    variant: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the manifest dictionary for one training arm."""
    revision, git_ok, dirty = _git_revision()
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "git_commit": revision,
        "git_available": git_ok,
        "git_dirty": dirty,
        "source_sha256": _source_hashes(),
        "dependencies": _dependency_versions(),
        "toolchain": _toolchain(),
        "command_line": [sys.executable, *sys.argv],
        "variant": variant,
        "seed": cfg.seed,
        "config": cfg.to_resolved_dict(),
        "parameters": {
            "total": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "breakdown": model.param_breakdown(),
        },
    }
    if extra:
        manifest["extra"] = extra
    return manifest
