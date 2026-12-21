"""In-tree provenance: path containment checks and per-run code snapshots.

Hard rule (D-0036, section 10): every model/training/evaluation/corpus-selection
or launcher/thermal/keep-awake script lives under ``code/`` in this repository.
A run carries a ``code_snapshot/`` of the exact files that were executed plus a
``manifest.json`` recording sha256, byte sizes, git HEAD, torch/CUDA versions
and the resolved command line. The snapshot, not the live tree, defines the
run.

The wrapper refuses to launch when any configured path resolves outside the
repository root, or when the snapshot cannot be written.
"""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from .config import Config

REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = REPO_ROOT / "code"

# Files executed by a training run: the launcher plus the imported package.
SNAPSHOT_FILES = [
    CODE_ROOT / "train.py",
    *sorted((CODE_ROOT / "nwlm").glob("*.py")),
]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_head() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    return "unknown"


def _toolchain() -> dict[str, str]:
    info: dict[str, str] = {
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_version"] = torch.version.cuda or "unknown"
        info["cudnn_version"] = str(torch.backends.cudnn.version())
    except ImportError:
        info["torch_version"] = "not-installed"
    return info


def resolve_in_tree(path: str | Path) -> Path | None:
    """Return the resolved path inside the repo, or ``None`` if it escapes."""
    if path is None:
        return None
    candidate = Path(path).expanduser().resolve()
    try:
        candidate.relative_to(REPO_ROOT)
    except ValueError:
        return None
    return candidate


def config_paths_outside_tree(cfg: Config) -> list[str]:
    """List configured paths that resolve outside the repository root."""
    suspects = {
        "data_dir": cfg.data_dir,
        "output_dir": cfg.output_dir,
        "results_dir": cfg.results_dir,
        "extra_data_dir": cfg.extra_data_dir,
    }
    violations: list[str] = []
    for label, value in suspects.items():
        if value is None:
            continue
        if resolve_in_tree(value) is None:
            violations.append(f"{label}={value}")
    return violations


def _relative_to_code(path: Path) -> str:
    return path.relative_to(CODE_ROOT).as_posix()


def collect_snapshot(
    run_dir: Path,
    command_line: list[str] | None = None,
    extras: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Copy executed source files into ``run_dir/code_snapshot/`` and write the
    snapshot manifest. Raises ``OSError`` if the snapshot cannot be written.

    ``extras`` may carry the resolved config, per-module parameter counts and the
    GPU model; it is merged into the manifest either here or later via
    :func:`attach_snapshot_extras` once the model has been built.
    """
    run_dir = Path(run_dir)
    snapshot_dir = run_dir / "code_snapshot"
    snapshot_dir.mkdir(parents=True, exist_ok=True)

    files: dict[str, dict[str, Any]] = {}
    for source in SNAPSHOT_FILES:
        if not source.exists():
            continue
        rel = _relative_to_code(source)
        dest = snapshot_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
        files[rel] = {
            "sha256": _sha256_file(source),
            "bytes": source.stat().st_size,
        }

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "git_commit": _git_head(),
        "toolchain": _toolchain(),
        "command_line": command_line or [sys.executable, *sys.argv],
        "files": files,
    }
    if extras:
        manifest["run"] = extras
    manifest_path = snapshot_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def attach_snapshot_extras(run_dir: Path, extras: dict[str, Any]) -> dict[str, Any]:
    """Merge post-build facts (resolved config, parameters, GPU) into the
    snapshot manifest written earlier at pre-launch. Raises ``OSError`` if the
    snapshot manifest is missing or cannot be rewritten.
    """
    run_dir = Path(run_dir)
    manifest_path = run_dir / "code_snapshot" / "manifest.json"
    if not manifest_path.exists():
        raise OSError(f"snapshot manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["run"] = extras
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def verify_snapshot(run_dir: Path) -> tuple[bool, list[str]]:
    """Check the snapshot manifest against both the copied snapshot files and
    the current in-tree files. Returns ``(ok, reasons)``.
    """
    reasons: list[str] = []
    snapshot_dir = Path(run_dir) / "code_snapshot"
    manifest_path = snapshot_dir / "manifest.json"
    if not manifest_path.exists():
        return False, [f"missing snapshot manifest: {manifest_path}"]

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.get("files", {})
    if not files:
        reasons.append("snapshot manifest records no files")

    for rel, recorded in files.items():
        copied = snapshot_dir / rel
        if not copied.exists():
            reasons.append(f"snapshot file missing: {rel}")
            continue
        copied_hash = _sha256_file(copied)
        if copied_hash != recorded["sha256"]:
            reasons.append(f"snapshot copy hash mismatch: {rel}")
        in_tree = CODE_ROOT / rel
        if in_tree.exists():
            if _sha256_file(in_tree) != recorded["sha256"]:
                reasons.append(f"hash diverged from in-tree file: {rel}")
        else:
            reasons.append(f"recorded file no longer in tree: {rel}")

    for field in ("git_commit", "toolchain", "command_line"):
        if field not in manifest:
            reasons.append(f"manifest missing field: {field}")

    return len(reasons) == 0, reasons


def recent_runs(limit: int = 2) -> list[Path]:
    """Most recently modified run directories under ``runs/``."""
    runs_root = REPO_ROOT / "runs"
    if not runs_root.is_dir():
        return []
    candidates = [p for p in runs_root.iterdir() if p.is_dir()]
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[:limit]


RETENTION_AUDIT = REPO_ROOT / "report" / "CODE_RETENTION_AUDIT.md"
_AUDIT_STATUSES = ("VERIFIED", "UNRETAINED", "UNTRACEABLE")


def read_retention_audit() -> dict[str, str]:
    """Read the cross-line per-run retention audit, if it exists.

    This gate does not repeat the full per-run audit; it only parses the
    status table written by the other line and surfaces any disagreement with
    the in-tree computed status. Computed in-tree verification stays
    authoritative; the audit file is a read-only cross-check.
    """
    if not RETENTION_AUDIT.is_file():
        return {}
    entries: dict[str, str] = {}
    try:
        lines = RETENTION_AUDIT.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return {}
    for line in lines:
        if "|" not in line:
            continue
        cells = [cell.strip(" `") for cell in line.split("|")]
        run = next((cell for cell in cells if cell and cell[0].isdigit() and "-" in cell), None)
        status = next((cell for cell in cells if cell in _AUDIT_STATUSES), None)
        if run and status:
            entries[run] = status
    return entries


def retention_status(run_dir: Path) -> str:
    """Classify a run's retention: ``VERIFIED`` / ``UNRETAINED`` / ``UNTRACEABLE``.

    - ``VERIFIED``: a snapshot manifest verifies against the copied files and the
      current in-tree files.
    - ``UNRETAINED``: no snapshot, but a git commit is recorded in a metrics
      JSON from which the code could in principle be reconstructed.
    - ``UNTRACEABLE``: no snapshot and no recorded commit.
    """
    run_dir = Path(run_dir)
    ok, _ = verify_snapshot(run_dir)
    if ok:
        return "VERIFIED"
    metrics = list(run_dir.glob("results/*metrics*.json"))
    for metric in metrics:
        try:
            payload = json.loads(metric.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        commit = payload.get("git_commit") or (payload.get("provenance") or {}).get("git_commit")
        if commit and commit != "unknown":
            return "UNRETAINED"
    return "UNTRACEABLE"


def _report_cited_runs() -> list[str]:
    """Run directory names referenced under ``report/**``."""
    report_root = REPO_ROOT / "report"
    cited: set[str] = set()
    if not report_root.is_dir():
        return []
    for markdown in report_root.rglob("*.md"):
        try:
            text = markdown.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for token in text.split():
            token = token.strip("`).,;:")
            if token.startswith("runs/"):
                name = token.split("/", 1)[1].split("/", 1)[0]
                if name:
                    cited.add(name)
    return sorted(cited)


def provenance_gate(limit: int = 2) -> dict[str, Any]:
    """g0 precondition gate.

    Checks:
      1. The ``limit`` most recent runs carry a complete snapshot manifest whose
         hashes match the in-tree files.
      2. Every run cited from ``report/**`` is retention ``VERIFIED``;
         ``UNRETAINED`` / ``UNTRACEABLE`` citations fail the gate.
    """
    results: list[dict[str, Any]] = []
    for run_dir in recent_runs(limit):
        ok, reasons = verify_snapshot(run_dir)
        results.append(
            {
                "run": run_dir.name,
                "passes": ok,
                "retention": retention_status(run_dir),
                "reasons": reasons,
            }
        )

    citations: list[dict[str, Any]] = []
    for name in _report_cited_runs():
        run_dir = REPO_ROOT / "runs" / name
        if not run_dir.is_dir():
            citations.append({"run": name, "retention": "MISSING", "passes": False})
            continue
        status = retention_status(run_dir)
        citations.append({"run": name, "retention": status, "passes": status == "VERIFIED"})

    audit_entries = read_retention_audit()
    disagreements: list[dict[str, str]] = []
    for item in results + citations:
        audited = audit_entries.get(item["run"])
        if audited and audited != item["retention"]:
            disagreements.append(
                {"run": item["run"], "computed": item["retention"], "audit": audited}
            )

    snapshot_ok = all(item["passes"] for item in results) and bool(results)
    citation_ok = all(item["passes"] for item in citations)
    return {
        "gate": "g0-provenance",
        "passes": snapshot_ok and citation_ok,
        "snapshot_check": {"limit": limit, "runs": results},
        "citation_check": {"runs": citations},
        "retention_audit": {
            "path": str(RETENTION_AUDIT),
            "present": RETENTION_AUDIT.is_file(),
            "entries": audit_entries,
            "disagreements": disagreements,
        },
    }
