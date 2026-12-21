"""Run rank-stats inference for one arm without rewriting the report table.

Thin driver over ``code/tools/rank_stats.py``: the normal ``main()`` also
re-renders ``report/ARM_RANK_TABLE.md``, which is outside the runs zone. This
driver calls ``evaluate_arm`` directly and leaves the report file untouched.

Usage::

    python runs/tools/run_rank_stats.py --arm A14_tied256_copyctx_s43
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_TOOLS = Path(__file__).resolve().parents[2] / "code" / "tools"
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))

import rank_stats as rs  # noqa: E402
from nwlm.utils import get_device  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, help="registry arm id")
    parser.add_argument("--force", action="store_true", help="rewrite existing file")
    args = parser.parse_args()

    registry = rs.load_json(rs.REGISTRY_PATH)
    arm = next((a for a in registry["arms"] if a["id"] == args.arm), None)
    if arm is None:
        raise SystemExit(f"arm not found: {args.arm}")

    payload = rs.evaluate_arm(arm, get_device(), force=args.force)
    summary = {
        f"{r['split']}_{r['denominator']}": {"n": r["n"], "mask_rule": r["mask_rule"]}
        for r in payload["records"]
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
