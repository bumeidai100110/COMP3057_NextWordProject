"""Per-run code snapshot CLI (D-0036, section 10).

Copies the exact executed source files into ``runs/<run>/code_snapshot/`` and
writes ``manifest.json`` with sha256, byte sizes, git HEAD, torch/CUDA versions
and the resolved command line. The same module backs the wrapper's pre-launch
snapshot and the g0 provenance gate.

Usage::

    python code/tools/snapshot_run_code.py --run-dir runs/<run>
    python code/tools/snapshot_run_code.py --check --run-dir runs/<run>
    python code/tools/snapshot_run_code.py --gate
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from nwlm.provenance import collect_snapshot, provenance_gate, verify_snapshot  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Snapshot executed code for a run.")
    parser.add_argument("--run-dir", type=Path, help="Run directory to snapshot.")
    parser.add_argument("--check", action="store_true", help="Verify an existing snapshot.")
    parser.add_argument("--gate", action="store_true", help="Run the g0 provenance gate.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.gate:
        report = provenance_gate()
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if report["passes"] else 1

    if args.run_dir is None:
        print("--run-dir is required unless --gate is set", file=sys.stderr)
        return 2

    if args.check:
        ok, reasons = verify_snapshot(args.run_dir)
        print(json.dumps({"run": args.run_dir.name, "passes": ok, "reasons": reasons}, indent=2))
        return 0 if ok else 1

    manifest = collect_snapshot(args.run_dir)
    print(json.dumps({"run": args.run_dir.name, "files": len(manifest["files"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
