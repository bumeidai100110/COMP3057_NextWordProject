"""Stage-4 artifact self-check: JSON parsability, provenance keys, source
coverage in the comparison artifact, subset count cross-checks and edge-case
verdicts. Exits 1 if any check fails; prints the measured value for each.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[1]
ROOT = _CODE_DIR.parent
RESULTS = ROOT / "runs" / "2026-11-26-morph" / "results"

PROV_KEYS = {"git_commit", "git_dirty", "python_version", "torch_version", "device", "seed"}
EXPECTED_COUNTS = {
    "test_id": {"word_target": 102_174, "oov_target": 2_029, "freq_0_2": 2_029, "freq_3_5": 1_449},
    "test_ood": {"word_target": 270_385, "oov_target": 14_706, "freq_0_2": 14_706, "freq_3_5": 4_503},
}


def main() -> int:
    failures: list[str] = []

    payload: dict[str, dict] = {}
    for name in ["m1_eval.json", "m2_eval.json", "comparison.json", "rule_assembly.json", "edge_cases.json"]:
        try:
            payload[name] = json.load(open(RESULTS / name, encoding="utf-8"))
            print(f"[PASS] parse {name}")
        except Exception as exc:  # noqa: BLE001 - surface any parse failure
            failures.append(f"parse {name}: {exc}")
            print(f"[FAIL] parse {name}: {exc}")

    for variant in ["m1_eval.json", "m2_eval.json"]:
        prov = payload[variant].get("provenance", {})
        missing = PROV_KEYS - set(prov.keys())
        if missing:
            failures.append(f"{variant} provenance missing {missing}")
            print(f"[FAIL] {variant} provenance missing {missing}")
        else:
            print(f"[PASS] {variant} provenance six keys")

    # Comparison source coverage.
    comparison = payload["comparison.json"]["comparison"]
    missing_source: list[str] = []

    def walk(node: object, path: str) -> None:
        if isinstance(node, dict):
            if "value" in node:
                if "source" not in node:
                    missing_source.append(path)
                return
            for key, value in node.items():
                walk(value, f"{path}.{key}")

    walk(comparison, "comparison")
    if missing_source:
        failures.append(f"comparison cells missing source: {len(missing_source)}")
        print(f"[FAIL] comparison cells missing source: {len(missing_source)}")
    else:
        print("[PASS] comparison every numeric cell carries a source")

    # Subset count cross-checks on the M2 eval JSON.
    m2 = payload["m2_eval.json"]
    for split, expected in EXPECTED_COUNTS.items():
        actual_word = m2["splits"][split]["target_classes"]["word_target"]["surface_flat"]["n"]
        actual_oov = m2["splits"][split]["subsets"]["oov_target"]["surface_flat"]["n"]
        actual_f02 = m2["splits"][split]["subsets"]["freq_0_2"]["surface_flat"]["n"]
        actual_f35 = m2["splits"][split]["subsets"]["freq_3_5"]["surface_flat"]["n"]
        pairs = {
            "word_target": (actual_word, expected["word_target"]),
            "oov_target": (actual_oov, expected["oov_target"]),
            "freq_0_2": (actual_f02, expected["freq_0_2"]),
            "freq_3_5": (actual_f35, expected["freq_3_5"]),
        }
        for name, (actual, exp) in pairs.items():
            if actual != exp:
                failures.append(f"{split}.{name} n={actual} != {exp}")
                print(f"[FAIL] {split}.{name} n={actual} != {exp}")
            else:
                print(f"[PASS] {split}.{name} n={actual}")

    # Edge-case verdicts must all be PASS.
    for case in payload["edge_cases.json"]["cases"]:
        if case["verdict"] != "PASS":
            failures.append(f"edge case {case['id']} verdict={case['verdict']}")
            print(f"[FAIL] edge case {case['id']} verdict={case['verdict']}")
        else:
            print(f"[PASS] edge case {case['id']}")

    print("=" * 70)
    if failures:
        print(f"STAGE-4 ARTIFACT CHECK FAILED: {failures}")
        return 1
    print("ALL STAGE-4 ARTIFACT CHECKS PASS: True")
    return 0


if __name__ == "__main__":
    sys.exit(main())
